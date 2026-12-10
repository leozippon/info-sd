"""CPU Unit & Integration Tests for Multi-Mutant Epistasis Specialization (Eq. 1–Eq. 6 & Trainer)."""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from scripts.epistasis_specialization.run_epistasis_arena import main as cli_main
from src.infosd.epistasis_specialization import (
    EPISTASIS_RUN_RECEIPT_SCHEMA,
    EpistasisObjectiveConfig,
    EpistasisRunSpec,
    FewShotBoltzmannEpistasisExtrapolator,
    apply_continuous_moe_routing,
    compute_epistasis_step_loss,
    compute_exact_eq1_permutation_joint_bits,
    compute_exact_eq2_subset_joint_bits,
    compute_walsh_hadamard_variance_explained,
    evaluate_double_mutant_cycles,
    evaluate_epistasis_ledger_ddp,
    extract_mutant_hidden_diff_features,
    run_epistasis_training,
    sample_epistasis_mask_batch,
    save_wsd_fork_checkpoint,
    score_multimutant_eq5,
    select_distal_ledger_sites,
    select_hetero_null_control_sites,
    select_patch_ledger_sites,
    verify_hetero_conditional_independence_gt,
)
from src.infosd.panmodal_arena.models import PanModalArenaModel
from src.infosd.panmodal_arena.spec import AA20, VOCAB_AA, build_toy_arena_spec
from src.infosd.core.io import assert_no_forbidden_infra_strings
from src.infosd.synthetic_pool.evaluation import spearman_corr
from src.infosd.synthetic_pool.hetero_benchmark import (
    HeteroBenchmarkConfig,
    HeteroSyntheticBenchmarkStore,
    build_hetero_synthetic_bundle,
)


def _make_helical_coords(seq_len: int) -> torch.Tensor:
    """Deterministic 3D alpha-helical folded hairpin coordinates (`[1, L, 3]`, ~3.8 A step + <8 A contacts)."""
    t = np.arange(seq_len, dtype=np.float32)
    half = seq_len // 2
    xyz = np.zeros((seq_len, 3), dtype=np.float32)
    for i in range(seq_len):
        if i < half:
            ang = 1.745 * float(i)
            xyz[i] = [2.3 * math.cos(ang), 2.3 * math.sin(ang), 1.5 * float(i)]
        else:
            j = seq_len - 1 - i
            ang = 1.745 * float(j) + 0.4
            xyz[i] = [2.3 * math.cos(ang) + 5.8, 2.3 * math.sin(ang), 1.5 * float(j)]
    _ = t
    return torch.from_numpy(xyz).unsqueeze(0)


@pytest.fixture(scope="module")
def mini_hetero_bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Self-contained miniature `synthetic_gt_hetero` bundle covering all 5 biophysical Hamiltonians."""
    bundle_dir = tmp_path_factory.mktemp("hetero_epi_bundle")
    cfg = HeteroBenchmarkConfig(
        seed=20261208,
        n_morphs_per_family=2,
        families_per_fold=1,
        unseen_fold_fraction=0.20,
        max_hubs_per_morph=2,
    )
    build_hetero_synthetic_bundle(
        bundle_dir,
        n_families=10,
        target_tokens=3_500,
        n_eval_train_sub=10,
        n_eval_unseen_homolog=10,
        n_eval_unseen_fold=10,
        seed=20261208,
        config=cfg,
    )
    return bundle_dir


def test_1_eq1_eq2_exact_mathematical_identity_and_l0_l3_hooks() -> None:
    """Test 1: Exact identity Eq. (2) `1/m`-subset cross-entropy == Eq. (1) `k!` permutation average (`atol=1e-6`)."""
    torch.manual_seed(20261208)
    for fam in ("isd_champion_moe_attnres_se3", "isd_champion_moe_engram_attnres_se3"):
        spec = build_toy_arena_spec(fam, d_model=64, n_heads=4, n_layers=4, d_ff=128, max_seq_len=128)
        model = PanModalArenaModel(spec).eval()

        rng = np.random.Generator(np.random.PCG64(101))
        seq_tokens = rng.integers(0, VOCAB_AA, size=40, dtype=np.int64)
        coords_3d = _make_helical_coords(40)
        site_subset = (3, 11, 19, 34)  # k = 4 -> 4! = 24 permutations vs 2^4 - 1 = 15 non-empty subsets

        # Pure-sequence mode (B_ext = 0)
        h_eq1_pure = compute_exact_eq1_permutation_joint_bits(model, seq_tokens, site_subset)
        h_eq2_pure = compute_exact_eq2_subset_joint_bits(model, seq_tokens, site_subset)
        assert abs(h_eq1_pure - h_eq2_pure) < 1.0e-6, (
            f"Eq. 1 ({h_eq1_pure}) != Eq. 2 ({h_eq2_pure}) on {fam} pure-seq"
        )

        # 3D-conditioned mode (B_ext^{3D} > 0)
        h_eq1_3d = compute_exact_eq1_permutation_joint_bits(
            model, seq_tokens, site_subset, coords_xyz=coords_3d
        )
        h_eq2_3d = compute_exact_eq2_subset_joint_bits(
            model, seq_tokens, site_subset, coords_xyz=coords_3d
        )
        assert abs(h_eq1_3d - h_eq2_3d) < 1.0e-6, (
            f"Eq. 1 ({h_eq1_3d}) != Eq. 2 ({h_eq2_3d}) on {fam} 3D-cond"
        )

    # Verify pure L0 default config (`0` extra regularizers) & exact per-sequence `1/(B * m_b)` weights
    cfg_l0 = EpistasisObjectiveConfig()
    assert cfg_l0.level == "L0"
    assert cfg_l0.is_pure_l0

    spec_m = build_toy_arena_spec("isd_champion_moe_attnres_se3", max_seq_len=128)
    model_m = PanModalArenaModel(spec_m).train()
    valid_mask = torch.ones((6, 48), dtype=torch.bool)
    valid_mask[5, 30:] = False  # variable-length row L_5 = 30 -> k_5 = 4
    rng_m = np.random.Generator(np.random.PCG64(777))
    mask_t, weights_t, _ = sample_epistasis_mask_batch(valid_mask, cfg=cfg_l0, rng=rng_m)

    # Every valid row's masked weights must sum to exactly `1 / B_valid` = `1 / 6`!
    row_w_sums = weights_t.sum(dim=1).numpy()
    np.testing.assert_allclose(row_w_sums, np.full(6, 1.0 / 6.0), atol=1.0e-6)
    assert not bool((mask_t & (~valid_mask)).any().item())

    target_ids = torch.randint(0, VOCAB_AA, (6, 48), dtype=torch.long)
    coords_b = _make_helical_coords(48).expand(6, -1, -1).clone()
    loss_l0, metrics_l0 = compute_epistasis_step_loss(
        model_m,
        target_ids,
        valid_mask,
        cfg=cfg_l0,
        rng=rng_m,
        precision="fp32",
        coords_xyz=coords_b,
    )
    assert torch.isfinite(loss_l0)
    assert "l2_sym_loss" not in metrics_l0

    # Verify single-factor OFF-by-default ablation toggles execute cleanly one at a time
    for ab_cfg in (
        EpistasisObjectiveConfig(level="L1", enable_l1_multipocket=True),
        EpistasisObjectiveConfig(level="L1", enable_l1_uncertainty_weight=True),
        EpistasisObjectiveConfig(level="L2", enable_l2_path_sym=True, l2_sym_batch_fraction=0.5),
        EpistasisObjectiveConfig(level="L3", enable_l3_pocket_geom_soften=True),
    ):
        loss_ab, metrics_ab = compute_epistasis_step_loss(
            model_m,
            target_ids,
            valid_mask,
            cfg=ab_cfg,
            rng=np.random.Generator(np.random.PCG64(888)),
            precision="fp32",
            coords_xyz=coords_b,
        )
        assert torch.isfinite(loss_ab)
        if ab_cfg.enable_l2_path_sym:
            assert "l2_sym_loss" in metrics_ab

    # Verify L3b threshold-continuous MoE routing continuity across expert-tie boundary!
    n_patched = apply_continuous_moe_routing(model_m, enabled=True)
    assert n_patched == spec_m.n_layers
    model_m.eval()
    with torch.no_grad():
        out_cont = model_m(target_ids[:2], valid_mask[:2])
        assert torch.isfinite(out_cont.aa_logits).all()
    assert apply_continuous_moe_routing(model_m, enabled=False) == 0


def test_2_eq5_exact_normalization_trie_cache_equivalence_and_block_antisymmetry() -> None:
    """Test 2: Eq. (5) exact `20^2=400` normalization (`1.0 +- 1e-5`), Trie cache bit-exactness, & block antisymmetry."""
    torch.manual_seed(20261209)
    spec = build_toy_arena_spec(
        "isd_champion_moe_engram_attnres_se3",
        d_model=64,
        n_heads=4,
        n_layers=4,
        d_ff=128,
        max_seq_len=128,
    )
    model = PanModalArenaModel(spec).eval()

    wt_str = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY"  # L = 40 -> 0.15 * 40 = 6
    coords_40 = _make_helical_coords(40)
    hom_ids = torch.randint(0, VOCAB_AA, (1, 2, 40), dtype=torch.long)
    hom_val = torch.ones((1, 2), dtype=torch.bool)

    # 2A. Exact probability normalization over all V^2 = 20^2 = 400 combinations on fixed M = (5, 18)
    fixed_sites = (5, 18)
    wt_pair = (wt_str[fixed_sites[0]], wt_str[fixed_sites[1]])
    all_400_mutants = [
        (fixed_sites, wt_pair, (a1, a2))
        for a1, a2 in itertools.product(AA20, AA20)
    ]
    res_400 = score_multimutant_eq5(
        model,
        wt_str,
        all_400_mutants,
        track="3d_cond",
        coords_xyz=coords_40,
        batch_size=64,
        precision="fp32",
        strip_unchanged_sites=False,
        use_trie_cache=True,
    )
    prob_sum_pi = float(np.sum(np.exp(res_400.log_p_forward_pi)))
    prob_sum_mix = float(np.sum(np.exp(res_400.log_p_path_mixture)))
    assert abs(prob_sum_pi - 1.0) <= 1.0e-5, f"Shared-order P_pi sum={prob_sum_pi} != 1.0"
    assert abs(prob_sum_mix - 1.0) <= 1.0e-5, f"Mixture P_mix sum={prob_sum_mix} != 1.0"
    # Prefix-tree deduplication: 2 single-site marginals + 1 root {5,18} + 20 + 20 = <= 43 contexts (vs 1600+ uncached!)
    assert res_400.n_unique_contexts_evaluated <= 43

    # WT entry in the 400 library must have exact 0.0 Delta E_total, Delta E_add, and Delta E_epi
    wt_idx_400 = AA20.index(wt_pair[0]) * 20 + AA20.index(wt_pair[1])
    assert abs(float(res_400.delta_e_total[wt_idx_400])) < 1.0e-10
    assert abs(float(res_400.delta_e_add[wt_idx_400])) < 1.0e-10
    assert abs(float(res_400.delta_e_epi[wt_idx_400])) < 1.0e-10

    # 2B. Bit-exact equivalence (`atol=1e-6`) between PrefixContextTrieCache and uncached evaluation across k=1..4 & tracks
    mixed_mutants = [
        ((2,), (wt_str[2],), ("W",)),  # k = 1
        ((5, 18), (wt_str[5], wt_str[18]), ("Y", "R")),  # k = 2 (2! = 2 perms)
        ((5, 18), (wt_str[5], wt_str[18]), ("Y", "K")),  # k = 2 sharing prefix (5->Y)!
        ((3, 11, 27), (wt_str[3], wt_str[11], wt_str[27]), ("V", "L", "F")),  # k = 3 (3! = 6 perms)
        (
            (1, 9, 17, 29),
            (wt_str[1], wt_str[9], wt_str[17], wt_str[29]),
            ("M", "D", "K", "T"),
        ),  # k = 4 (forward pi + reverse pi_rev antithetic)
    ]
    for track_name in ("pure_seq", "3d_cond", "homolog_cond", "joint_3d_homolog"):
        cached = score_multimutant_eq5(
            model,
            wt_str,
            mixed_mutants,
            track=track_name,
            coords_xyz=coords_40,
            homolog_ids=hom_ids,
            homolog_valid=hom_val,
            batch_size=8,
            precision="fp32",
            use_trie_cache=True,
        )
        uncached = score_multimutant_eq5(
            model,
            wt_str,
            mixed_mutants,
            track=track_name,
            coords_xyz=coords_40,
            homolog_ids=hom_ids,
            homolog_valid=hom_val,
            batch_size=1,
            precision="fp32",
            use_trie_cache=False,
        )
        np.testing.assert_allclose(cached.delta_e_total, uncached.delta_e_total, atol=1.0e-6)
        np.testing.assert_allclose(cached.delta_e_add, uncached.delta_e_add, atol=1.0e-6)
        np.testing.assert_allclose(cached.delta_e_epi, uncached.delta_e_epi, atol=1.0e-6)
        np.testing.assert_allclose(cached.log_p_forward_pi, uncached.log_p_forward_pi, atol=1.0e-6)

    # 2C. High-mutation `k / L > 0.15` contact-cluster block stepping (k = 11 on L = 40 -> 27.5% > 15%, >= 3 blocks!)
    high_sites = (0, 2, 7, 11, 15, 19, 23, 27, 31, 35, 38)  # k = 11, max_block = floor(0.12 * 40) = 4 -> >= 3 blocks
    mut_chars_list = list(wt_str)
    for pos in high_sites:
        orig_id = AA20.index(wt_str[pos])
        mut_chars_list[pos] = AA20[(orig_id + 5) % VOCAB_AA]
    mut_str_high = "".join(mut_chars_list)

    fwd_high = score_multimutant_eq5(
        model,
        wt_str,
        [mut_str_high],
        track="3d_cond",
        coords_xyz=coords_40,
        batch_size=16,
        precision="fp32",
        use_trie_cache=True,
    )
    fwd_high_uncached = score_multimutant_eq5(
        model,
        wt_str,
        [mut_str_high],
        track="3d_cond",
        coords_xyz=coords_40,
        batch_size=1,
        precision="fp32",
        use_trie_cache=False,
    )
    rev_high = score_multimutant_eq5(
        model,
        mut_str_high,
        [wt_str],
        track="3d_cond",
        coords_xyz=coords_40,
        batch_size=16,
        precision="fp32",
        use_trie_cache=True,
    )
    assert bool(fwd_high.used_block_stepping[0])
    assert bool(rev_high.used_block_stepping[0])
    np.testing.assert_allclose(fwd_high.delta_e_total, fwd_high_uncached.delta_e_total, atol=1.0e-6)
    # Exact antisymmetry: Delta E(WT -> mut) == -Delta E(mut -> WT)!
    assert abs(float(fwd_high.delta_e_total[0]) + float(rev_high.delta_e_total[0])) < 1.0e-6

    # 2D. Double-mutant cycle evaluator & Walsh-Hadamard 1..3 order decomposition check
    rng_cyc = np.random.Generator(np.random.PCG64(42))
    ea = rng_cyc.uniform(-2.5, 0.4, size=32)
    eb = rng_cyc.uniform(-2.5, 0.4, size=32)
    true_coup = np.zeros(32, dtype=np.float64)
    # Inject 6 compensatory salt-bridge swaps (both singles deleterious, double rescues above WT!)
    ea[:6] = -1.8
    eb[:6] = -1.7
    true_coup[:6] = 4.2
    # Inject 4 dead-floor singles
    ea[6:10] = -8.0
    z_lat_a = ea
    z_lat_b = eb
    z_lat_ab = ea + eb + true_coup
    y_wt = 1.0 / (1.0 + math.exp(-1.5))
    ya = 1.0 / (1.0 + np.exp(-(1.5 + z_lat_a)))
    yb = 1.0 / (1.0 + np.exp(-(1.5 + z_lat_b)))
    yab = 1.0 / (1.0 + np.exp(-(1.5 + z_lat_ab)))

    cyc_eval = evaluate_double_mutant_cycles(
        y_wt=y_wt,
        y_single_a=ya,
        y_single_b=yb,
        y_double_ab=yab,
        delta_e_single_a=ea,
        delta_e_single_b=eb,
        delta_e_double_total=z_lat_ab,
        dead_floor=0.01,
        sign_epistasis_tau=0.15,
    )
    assert cyc_eval["n_filtered_dead_floor"] == 4
    assert cyc_eval["n_compensatory_sign_epistasis"] == 6
    assert cyc_eval["sign_epistasis_auroc_delta_e_epi"] > 0.99
    assert cyc_eval["double_fitness_spearman_eq5_total"] > cyc_eval["double_fitness_spearman_linear_add"]

    # 3-site binary combinatorial cube Walsh-Hadamard ANOVA sum of variance fractions == 1.0
    g_cube = np.array(list(itertools.product([0, 1], repeat=3)), dtype=np.int64)
    s_cube = (2 * g_cube - 1).astype(np.float64)  # {-1, +1}^3 orthogonal Walsh-Hadamard basis
    y_cube = (
        1.2 * s_cube[:, 0]
        - 0.8 * s_cube[:, 1]
        + 2.0 * (s_cube[:, 0] * s_cube[:, 1])
        - 1.5 * (s_cube[:, 0] * s_cube[:, 1] * s_cube[:, 2])
    )
    wh = compute_walsh_hadamard_variance_explained(g_cube, y_cube, max_order=3)
    assert abs(sum(wh["fraction_by_order"].values()) - 1.0) < 1.0e-12
    expected_f3 = (1.5**2) / (1.2**2 + 0.8**2 + 2.0**2 + 1.5**2)
    assert abs(wh["fraction_by_order"][3] - expected_f3) < 1.0e-12


def test_3_eq3_orthogonal_ledger_closure_and_hetero_null_control(mini_hetero_bundle: Path) -> None:
    """Test 3: Eq. (3) exact orthogonal closure (`< 1e-9`) & within-protein strictly uncoupled `null_control`."""
    store = HeteroSyntheticBenchmarkStore(mini_hetero_bundle)
    ensemble = store.load_ensemble()
    uf_ds = store.get_split("eval_unseen_fold")

    checked_folded = 0
    for i in range(uf_ds.n_sequences):
        rec = uf_ds.get_item_numpy(i)
        fam = ensemble.get_family(int(rec["family_id"]))
        morph = fam.morphs[int(rec["morph_idx"])]
        wt_tok = np.asarray(rec["tokens"], dtype=np.uint8)
        cb = np.asarray(rec["cb_coords"], dtype=np.float64)

        # Within-protein null_control site group must have strictly zero pairwise & triad couplings (< 1e-10)
        null_sites = select_hetero_null_control_sites(morph, wt_tok)
        assert null_sites is not None and 4 <= len(null_sites) <= 8
        max_gt_epi = verify_hetero_conditional_independence_gt(morph, wt_tok, null_sites, atol=1.0e-10)
        assert max_gt_epi < 1.0e-10

        # Verify patch (< 8.0 A to seed) and distal (all pairwise > 15.0 A and |i-j| >= 12) geometry
        patch_sites = select_patch_ledger_sites(cb)
        distal_sites = select_distal_ledger_sites(cb)
        if patch_sites is not None and distal_sites is not None:
            checked_folded += 1
            assert 4 <= len(patch_sites) <= 10
            assert 4 <= len(distal_sites) <= 10
            for a_idx in range(len(distal_sites)):
                for b_idx in range(a_idx + 1, len(distal_sites)):
                    u, v = distal_sites[a_idx], distal_sites[b_idx]
                    assert abs(u - v) >= 12
                    assert float(np.linalg.norm(cb[u] - cb[v])) > 15.0

    assert checked_folded >= 4

    # Evaluate Eq. (3) ledgers + 2-body & 3-body non-additive couplings on a toy Champion Fusion model
    torch.manual_seed(20261210)
    spec = build_toy_arena_spec("isd_champion_moe_attnres_se3", max_seq_len=512)
    model = PanModalArenaModel(spec).eval()

    ledger_out = evaluate_epistasis_ledger_ddp(
        model,
        hetero_store=store,
        hetero_split="eval_unseen_fold",
        track="3d_cond",
        max_proteins=8,
        batch_size=16,
        precision="fp32",
        evaluate_nonadditive_couplings=True,
    )
    ledgers = ledger_out["ledgers"]
    for lname in ("patch", "distal", "null_control"):
        assert lname in ledgers
        entry = ledgers[lname]
        assert entry["n_proteins"] > 0
        # Exact Eq. (3) orthogonal closure: (delta_h_add + delta_h_epi) == delta_h_useful
        closure_diff = abs((entry["delta_h_add"] + entry["delta_h_epi"]) - entry["delta_h_useful"])
        assert closure_diff < 1.0e-9
        assert entry["Delta_cal_add"] >= 0.0
        assert entry["Delta_cal_joint"] >= 0.0

    nonadd = ledger_out["nonadditive_coupling_eval"]
    assert nonadd is not None
    assert nonadd["n_coupled_2body_pairs"] > 0
    assert nonadd["n_uncoupled_null_pairs"] > 0
    assert nonadd["uncoupled_null_max_abs_gt_epi"] < 1.0e-10


def test_4_eq6_few_shot_boltzmann_epistasis_extrapolator() -> None:
    """Test 4: Eq. (6) `FewShotBoltzmannEpistasisExtrapolator` recovers 2-state cliff + triads from `k<=2` -> `k>=3`."""
    torch.manual_seed(20261211)
    rng = np.random.Generator(np.random.PCG64(20261211))

    # First verify frozen mutated-site hidden-state difference extractor `phi(S) = sum_{i in M}(h_i^mut - h_i^WT)`
    spec = build_toy_arena_spec("isd_champion_moe_attnres_se3", d_model=64, max_seq_len=128)
    model = PanModalArenaModel(spec).eval()
    wt_seq = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY"

    # Build a synthetic 8-site mutational system with:
    #   - 1-body additive site effects `e_1[s]`,
    #   - 2-body & 3-body prior epistasis `Delta E_epi` captured by Eq. (5),
    #   - A structured hidden-feature GP residual `w_gp^T phi(S)`,
    #   - A sharp 2-state Boltzmann folding cliff `y = y_min + (y_max - y_min) / (1 + exp(-(z - z0)))`!
    sites_pool = (2, 6, 10, 14, 18, 22, 26, 30)
    mut_alleles = {p: AA20[(AA20.index(wt_seq[p]) + 3) % VOCAB_AA] for p in sites_pool}
    site_add = {
        2: -0.9,
        6: -0.6,
        10: 0.7,
        14: -1.1,
        18: 0.5,
        22: -0.8,
        26: 0.6,
        30: -0.4,
    }
    pair_epi = {
        (2, 6): 1.6,     # compensatory pair
        (10, 14): 1.4,   # compensatory pair
        (18, 22): -1.3,  # negative clash
        (26, 30): 0.9,
    }
    triad_epi = {
        (2, 6, 10): 1.5,
        (14, 18, 22): -1.6,
        (6, 14, 26): 1.3,
    }

    def _build_subset_records(subsets: list[tuple[int, ...]]) -> tuple[list[Any], np.ndarray, np.ndarray]:
        mut_specs = [
            (sub, tuple(wt_seq[p] for p in sub), tuple(mut_alleles[p] for p in sub))
            for sub in subsets
        ]
        de_add_arr = np.array([sum(site_add[p] for p in sub) for sub in subsets], dtype=np.float64)
        de_epi_arr = np.zeros(len(subsets), dtype=np.float64)
        for idx, sub in enumerate(subsets):
            s_set = set(sub)
            val = sum(v for (a, b), v in pair_epi.items() if a in s_set and b in s_set)
            val += sum(v for (a, b, c), v in triad_epi.items() if a in s_set and b in s_set and c in s_set)
            de_epi_arr[idx] = val
        return mut_specs, de_add_arr, de_epi_arr

    # Training set: ONLY low-order k in {1, 2} variants (`8` singles + `28` doubles = `36` variants)
    low_subsets = [(p,) for p in sites_pool] + list(itertools.combinations(sites_pool, 2))
    # Held-out test set: high-order k in {3, 4} combinations (`56` triples + `30` quads = `86` variants)
    high_subsets = list(itertools.combinations(sites_pool, 3)) + list(itertools.combinations(sites_pool, 4))[:30]

    tr_specs, tr_add, tr_epi = _build_subset_records(low_subsets)
    te_specs, te_add, te_epi = _build_subset_records(high_subsets)

    phi_tr = extract_mutant_hidden_diff_features(model, wt_seq, tr_specs, precision="fp32")
    phi_te = extract_mutant_hidden_diff_features(model, wt_seq, te_specs, precision="fp32")
    assert phi_tr.shape == (len(low_subsets), spec.d_model)
    assert phi_te.shape == (len(high_subsets), spec.d_model)

    w_gp_true = rng.normal(0.0, 0.35 / math.sqrt(spec.d_model), size=spec.d_model)
    true_ymin, true_ymax, true_z0 = -0.5, 2.5, -0.35
    true_a1, true_a2 = 1.35, 1.15

    z_tr_true = true_a1 * tr_add + true_a2 * tr_epi + (phi_tr @ w_gp_true)
    z_te_true = true_a1 * te_add + true_a2 * te_epi + (phi_te @ w_gp_true)
    y_tr = true_ymin + (true_ymax - true_ymin) / (1.0 + np.exp(-(z_tr_true - true_z0))) + rng.normal(
        0.0, 0.04, size=len(low_subsets)
    )
    y_te_clean = true_ymin + (true_ymax - true_ymin) / (1.0 + np.exp(-(z_te_true - true_z0)))
    y_te_noisy = y_te_clean + rng.normal(0.0, 0.04, size=len(high_subsets))

    extrap = FewShotBoltzmannEpistasisExtrapolator(n_cv_folds=5, seed=20261211)
    extrap.fit(tr_add, tr_epi, y_tr, phi_features=phi_tr)
    assert extrap.y_max_ > extrap.y_min_
    assert extrap.alpha_1_ >= 0.0
    assert extrap.alpha_2_ >= 0.0
    assert extrap.alpha_2_ > 0.3  # Learned strong non-zero epistatic prior weight!

    pred_te = extrap.predict(te_add, te_epi, phi_features=phi_te)

    # Compare against additive-only 2-state Boltzmann baseline (`Delta E_epi == 0`)
    add_only = FewShotBoltzmannEpistasisExtrapolator(n_cv_folds=5, seed=20261211)
    add_only.fit(tr_add, np.zeros_like(tr_epi), y_tr, phi_features=None)
    pred_add_only = add_only.predict(te_add, np.zeros_like(te_epi), phi_features=None)

    rho_full = spearman_corr(pred_te.mean, y_te_clean)
    rho_add = spearman_corr(pred_add_only.mean, y_te_clean)
    rmse_full = float(np.sqrt(np.mean((pred_te.mean - y_te_clean) ** 2)))
    rmse_add = float(np.sqrt(np.mean((pred_add_only.mean - y_te_clean) ** 2)))

    assert rho_full > 0.92, f"Expected k>=3 Spearman rho > 0.92, got {rho_full:.4f}"
    assert rho_full > rho_add + 0.08
    assert rmse_full < rmse_add * 0.65

    # Verify GP uncertainty calibration: empirical 95% coverage & monotonic OOD epistemic growth
    assert np.all(pred_te.std > 0.0)
    z_scores = np.abs(y_te_noisy - pred_te.mean) / pred_te.std
    cov_95 = float(np.mean(z_scores <= 2.20))
    assert cov_95 >= 0.80, f"GP 95% uncertainty coverage too low: {cov_95:.3f}"

    pred_in_dist = extrap.predict(tr_add[:4], tr_epi[:4], phi_features=phi_tr[:4])
    orth_phi = rng.normal(0.0, 1.0, size=(4, spec.d_model))
    # Project orthogonal to training span so RBF distance is maximal
    q_basis, _ = np.linalg.qr(phi_tr.T)
    orth_phi = orth_phi - (orth_phi @ q_basis) @ q_basis.T
    pred_far_ood = extrap.predict(tr_add[:4], tr_epi[:4], phi_features=orth_phi)
    assert float(np.mean(pred_far_ood.latent_gp_std)) > float(np.mean(pred_in_dist.latent_gp_std))


def test_5_end_to_end_l0_wsd_fork_midtrain_vs_scratch_and_spot_resume(
    mini_hetero_bundle: Path,
    tmp_path: Path,
) -> None:
    """Test 5: End-to-end `L0` WSD-fork Mid-Train vs From-Scratch + simulated Spot preemption & atomic resume."""
    spec = build_toy_arena_spec(
        "isd_champion_moe_attnres_se3",
        d_model=64,
        n_heads=4,
        n_layers=4,
        d_ff=128,
        max_seq_len=512,
    )

    # 5A. Train From-Scratch with simulated Spot preemption mid-run (`global_step == 2`), then resume cleanly!
    scratch_dir = tmp_path / "scratch_out"
    scratch_spec = EpistasisRunSpec(
        run_id="test_step1_hetero_toy_champion_scratch_l0",
        pool_type="hetero_synthetic",
        model_spec=spec,
        train_mode="from_scratch",
        objective_cfg=EpistasisObjectiveConfig(level="L0"),
        epochs=2,
        milestone_epochs=(2,),
        global_batch_size=8,
        micro_batch_size=4,
        optimizer="muon",
        precision="fp32",
        checkpoint_interval_sec=0.01,  # Exercise periodic timer checkpointing too
        max_eval_sequences=8,
        seed=20261212,
    )

    preempt_rec = run_epistasis_training(
        scratch_spec,
        output_dir=scratch_dir,
        hetero_bundle_dir=mini_hetero_bundle,
        device="cpu",
        simulate_preempt_after_global_step=2,
    )
    assert preempt_rec["status"] == "preempted"
    assert int(preempt_rec["global_step"]) == 2
    ckpt_file = scratch_dir / "checkpoints" / f"{scratch_spec.run_id}.pt"
    assert ckpt_file.is_file()

    # Resume from the exact mid-epoch Spot checkpoint to completion!
    scratch_done = run_epistasis_training(
        scratch_spec,
        output_dir=scratch_dir,
        hetero_bundle_dir=mini_hetero_bundle,
        device="cpu",
    )
    assert scratch_done["schema"] == EPISTASIS_RUN_RECEIPT_SCHEMA
    assert scratch_done["status"] == "complete"
    assert scratch_done["resumed_from_checkpoint"] is True
    assert scratch_done["completed_epoch"] == 2
    assert len(scratch_done["milestones"]) == 1
    assert_no_forbidden_infra_strings(scratch_done, label="scratch_done")

    receipt_json = scratch_dir / "runs" / f"{scratch_spec.run_id}.json"
    receipt_sha = scratch_dir / "runs" / f"{scratch_spec.run_id}.json.sha256"
    assert receipt_json.is_file() and receipt_sha.is_file()

    # 5B. Save a WSD steady-state fork checkpoint (`*.wsd_fork.pt`) and execute Mid-Training via CLI!
    ckpt_payload = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    base_model = PanModalArenaModel(spec)
    base_model.load_state_dict(ckpt_payload["model_state_dict"])
    fork_path = tmp_path / "champion_toy_steady.wsd_fork.pt"
    fork_info = save_wsd_fork_checkpoint(
        fork_path,
        base_model,
        source_run_id="base_pretrain_mlm15",
        epoch=1,
        global_step=4,
        wsd_phase_fraction=0.75,
    )
    assert fork_path.is_file() and len(fork_info["sha256"]) == 64

    midtrain_dir = tmp_path / "midtrain_out"
    rc = cli_main(
        [
            "--run-id",
            "test_step1_hetero_toy_champion_midtrain_l0",
            "--pool-type",
            "hetero_synthetic",
            "--train-mode",
            "midtrain_from_wsd_fork",
            "--fork-checkpoint",
            str(fork_path),
            "--arch-family",
            "isd_champion_moe_attnres_se3",
            "--scale-tier",
            "toy",
            "--max-seq-len",
            "512",
            "--level",
            "L0",
            "--epochs",
            "2",
            "--milestone-epochs",
            "2",
            "--global-batch-size",
            "8",
            "--micro-batch-size",
            "4",
            "--precision",
            "fp32",
            "--max-eval-sequences",
            "8",
            "--hetero-bundle-dir",
            str(mini_hetero_bundle),
            "--output-dir",
            str(midtrain_dir),
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    mid_receipt_path = midtrain_dir / "runs" / "test_step1_hetero_toy_champion_midtrain_l0.json"
    mid_receipt = json.loads(mid_receipt_path.read_text(encoding="utf-8"))
    assert mid_receipt["status"] == "complete"
    assert mid_receipt["fork_provenance"]["fork_checkpoint_sha256"] == fork_info["sha256"]
    assert len(mid_receipt["milestones"]) == 1
    assert "epistasis_ledgers" in mid_receipt["milestones"][-1]
    assert_no_forbidden_infra_strings(mid_receipt, label="mid_receipt")

    # 5C. Quick Pure-Random capacity calibration track smoke check
    pr_dir = tmp_path / "purerand_out"
    rc_pr = cli_main(
        [
            "--run-id",
            "test_step1_purerand_toy_champion_l0",
            "--pool-type",
            "pure_random",
            "--arch-family",
            "isd_champion_moe_attnres_se3",
            "--scale-tier",
            "toy",
            "--max-seq-len",
            "256",
            "--epochs",
            "2",
            "--milestone-epochs",
            "2",
            "--global-batch-size",
            "8",
            "--micro-batch-size",
            "4",
            "--pure-random-n-sequences",
            "16",
            "--max-eval-sequences",
            "16",
            "--milestone-epochs",
            "1,2",
            "--precision",
            "fp32",
            "--output-dir",
            str(pr_dir),
            "--device",
            "cpu",
        ]
    )
    assert rc_pr == 0
    pr_receipt = json.loads((pr_dir / "runs" / "test_step1_purerand_toy_champion_l0.json").read_text(encoding="utf-8"))
    assert pr_receipt["status"] == "complete"
    assert "hill_fit_eq2_low_mask" in pr_receipt["summary_metrics"]


def test_boltzmann_large_span_no_overflow_and_aux_geom_pure_seq_supervision(
    tmp_path: Path,
    mini_hetero_bundle: Path,
) -> None:
    """Regression test for:
      1. `fit_1d_boltzmann_monotonic` / `evaluate_double_mutant_cycles` on large raw FACS/read-count
         DMS spans (`span >> 709.78`) under `torch.no_grad()` without `expm1` OverflowError;
      2. `compute_epistasis_step_loss` preserving continuous SE(3) training-time 3D dropout (`50%`
         `B_ext = 0` pure-seq) even if a caller passes `struct_mask`, supervising `aux_geom` strictly
         on `~active_3d_input` with cooldown `aux_scale = lr_scale^2`;
      3. `eval_epistasis_head_to_head.py` incremental disk cache & verified receipt output.
    """
    from scripts.epistasis_specialization.eval_epistasis_head_to_head import (
        main as eval_h2h_main,
    )
    from src.infosd.epistasis_specialization.protocol import (
        EpistasisObjectiveConfig,
        compute_epistasis_step_loss,
        eval_1d_boltzmann_monotonic,
        evaluate_double_mutant_cycles,
        fit_1d_boltzmann_monotonic,
    )
    from src.infosd.epistasis_specialization.trainer import save_wsd_fork_checkpoint

    # 1. Large-span (0 .. 50,000) 1D Boltzmann & double-mutant cycle fit under `torch.no_grad()`
    rng = np.random.Generator(np.random.PCG64(20261209))
    x_s = np.linspace(-6.0, 2.0, 48, dtype=np.float64)
    y_s = 1000.0 + 49000.0 / (1.0 + np.exp(-(1.2 * x_s + 2.0)))
    with torch.no_grad():
        params = fit_1d_boltzmann_monotonic(x_s, y_s)
        y_hat = eval_1d_boltzmann_monotonic(params, x_s)
        assert np.all(np.isfinite(y_hat))
        assert float(np.corrcoef(y_s, y_hat)[0, 1]) > 0.99
        cyc = evaluate_double_mutant_cycles(
            y_wt=50000.0,
            y_single_a=y_s[:24],
            y_single_b=y_s[24:],
            y_double_ab=0.5 * (y_s[:24] + y_s[24:]) - 2500.0,
            delta_e_single_a=x_s[:24],
            delta_e_single_b=x_s[24:],
            delta_e_double_total=x_s[:24] + x_s[24:] - 0.5,
            dead_floor=2000.0,
            sign_epistasis_tau=500.0,
        )
        assert math.isfinite(float(cyc["nonadd_residual_spearman_boltzmann_1d_add"]))

    # 2. Continuous SE(3) `aux_geom` pure-sequence (`~active_3d_input`) supervision & cooldown `aux_scale`
    spec = build_toy_arena_spec("isd_champion_moe_attnres_se3", max_seq_len=512)
    model = PanModalArenaModel(spec)
    model.train()
    bsz, seq_len = 16, 32
    tgt = torch.randint(0, 20, (bsz, seq_len), dtype=torch.long)
    val = torch.ones((bsz, seq_len), dtype=torch.bool)
    ncaco = torch.randn((bsz, seq_len, 4, 3), dtype=torch.float32) * 5.0
    all_true_sm = torch.ones((bsz, seq_len), dtype=torch.bool)

    loss_cd, metrics_cd = compute_epistasis_step_loss(
        model,
        tgt,
        val,
        cfg=EpistasisObjectiveConfig(level="L0"),
        rng=rng,
        precision="fp32",
        coords_ncaco=ncaco,
        struct_mask=all_true_sm,
        lr_scale=0.5,
        in_cooldown=True,
    )
    assert torch.isfinite(loss_cd)
    assert metrics_cd.get("aux_cooldown_scale") == pytest.approx(0.25)

    # 3. `eval_epistasis_head_to_head.py` end-to-end + cache hit on `hetero_synthetic`
    ckpt_p = tmp_path / "toy_l0.wsd_fork.pt"
    save_wsd_fork_checkpoint(ckpt_p, model, source_run_id="toy_l0", epoch=2, global_step=4)
    out_json = tmp_path / "h2h_eval.json"
    argv_h2h = [
        "--eval-id",
        "test_h2h_eval_cached",
        "--pool-type",
        "hetero_synthetic",
        "--arch-family",
        "isd_champion_moe_attnres_se3",
        "--scale-tier",
        "toy",
        "--max-seq-len",
        "512",
        "--l0-checkpoint",
        str(ckpt_p),
        "--hetero-bundle-dir",
        str(mini_hetero_bundle),
        "--max-eval-sequences",
        "4",
        "--precision",
        "fp32",
        "--device",
        "cpu",
        "--out-json",
        str(out_json),
    ]
    assert eval_h2h_main(argv_h2h) == 0
    assert out_json.is_file() and out_json.with_name("h2h_eval.json.sha256").is_file()
    # Second invocation exercises verified disk cache hit
    assert eval_h2h_main(argv_h2h) == 0


def test_final_step_preemption_zero_duplicate_steps_and_stagec_eval_hook(
    tmp_path: Path,
    mini_hetero_bundle: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Audit Item 4:
      1. Preemption at `simulate_preempt_after_global_step == total_steps` resumes with `0` duplicate
         optimizer steps (`global_step == total_steps`), runs the final milestone evaluation, and seals
         a SHA-256-verified receipt (plus legacy `completed_epoch == epochs` missing-milestone recovery);
      2. Resuming `run_epistasis_arena.py --final-eval-json ...` when training is already complete at
         `completed_step == total_steps` while `eval.json` is missing OR `eval.json.sha256` is corrupted
         executes `StageC` evaluation with `0` extra training steps and writes a SHA-256-verified `eval.json`.
    """
    from scripts.epistasis_specialization.eval_epistasis_head_to_head import (
        is_head_to_head_eval_verified,
    )
    import src.infosd.epistasis_specialization.trainer as trainer_mod
    from src.infosd.supply_demand.corpus import sha256_file
    from src.infosd.supply_demand.training import atomic_torch_save

    store = HeteroSyntheticBenchmarkStore(mini_hetero_bundle)
    n_train = store.get_split("train").n_sequences
    global_batch = 8
    steps_per_ep = max(1, n_train // global_batch)
    epochs = 2
    total_steps = steps_per_ep * epochs

    spec = build_toy_arena_spec(
        "isd_champion_moe_attnres_se3",
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=128,
        max_seq_len=512,
    )
    out_dir = tmp_path / "final_step_preempt_out"
    run_id = "test_final_step_preempt_l0"
    run_spec = EpistasisRunSpec(
        run_id=run_id,
        pool_type="hetero_synthetic",
        model_spec=spec,
        train_mode="from_scratch",
        objective_cfg=EpistasisObjectiveConfig(level="L0"),
        epochs=epochs,
        milestone_epochs=(1, 2),
        global_batch_size=global_batch,
        micro_batch_size=4,
        optimizer="muon",
        precision="fp32",
        max_eval_sequences=4,
        seed=20261220,
    )

    # 1A. Preempt at the exact final step `global_step == total_steps` (before epoch 2 milestone eval)
    preempt_rec = run_epistasis_training(
        run_spec,
        output_dir=out_dir,
        hetero_bundle_dir=mini_hetero_bundle,
        device="cpu",
        simulate_preempt_after_global_step=total_steps,
    )
    assert preempt_rec["status"] == "preempted"
    assert int(preempt_rec["global_step"]) == total_steps
    assert [int(m["epoch"]) for m in preempt_rec["milestones"]] == [1]
    assert not trainer_mod.is_epistasis_run_completed(out_dir / "runs", run_id)

    # Spy on `compute_epistasis_step_loss` to prove 0 optimizer steps execute on resume
    orig_step_loss = trainer_mod.compute_epistasis_step_loss
    step_loss_calls = 0

    def _counted_step_loss(*args: Any, **kwargs: Any):
        nonlocal step_loss_calls
        step_loss_calls += 1
        return orig_step_loss(*args, **kwargs)

    monkeypatch.setattr(trainer_mod, "compute_epistasis_step_loss", _counted_step_loss)

    done_rec = run_epistasis_training(
        run_spec,
        output_dir=out_dir,
        hetero_bundle_dir=mini_hetero_bundle,
        device="cpu",
    )
    assert step_loss_calls == 0
    assert done_rec["status"] == "complete"
    assert int(done_rec["global_step"]) == total_steps
    assert int(done_rec["completed_epoch"]) == epochs
    assert [int(m["epoch"]) for m in done_rec["milestones"]] == [1, 2]
    assert trainer_mod.is_epistasis_run_completed(out_dir / "runs", run_id)

    receipt_json = out_dir / "runs" / f"{run_id}.json"
    receipt_sha = out_dir / "runs" / f"{run_id}.json.sha256"
    assert receipt_sha.read_text(encoding="utf-8").strip().split()[0] == sha256_file(receipt_json)

    # 1B. Legacy checkpoint recovery (`completed_epoch == epochs, in_progress_epoch == 0` but missing final milestone)
    ckpt_path = out_dir / "checkpoints" / f"{run_id}.pt"
    ckpt_legacy = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_legacy["completed_epoch"] = epochs
    ckpt_legacy["in_progress_epoch"] = 0
    ckpt_legacy["completed_step_in_epoch"] = 0
    ckpt_legacy["milestones"] = [m for m in ckpt_legacy["milestones"] if int(m["epoch"]) != epochs]
    atomic_torch_save(ckpt_path, ckpt_legacy)
    receipt_json.unlink()
    receipt_sha.unlink()
    assert not trainer_mod.is_epistasis_run_completed(out_dir / "runs", run_id)

    recovered_rec = run_epistasis_training(
        run_spec,
        output_dir=out_dir,
        hetero_bundle_dir=mini_hetero_bundle,
        device="cpu",
    )
    assert step_loss_calls == 0
    assert recovered_rec["status"] == "complete"
    assert int(recovered_rec["global_step"]) == total_steps
    assert [int(m["epoch"]) for m in recovered_rec["milestones"]] == [1, 2]
    assert trainer_mod.is_epistasis_run_completed(out_dir / "runs", run_id)

    # 2. `run_epistasis_arena.py --final-eval-json` executes StageC when training is already complete
    #    both when `eval.json` is missing AND when `eval.json.sha256` is corrupted!
    ref_mlm_ckpt = tmp_path / "ref_mlm15.wsd_fork.pt"
    ref_model = PanModalArenaModel(spec)
    save_wsd_fork_checkpoint(ref_mlm_ckpt, ref_model, source_run_id="ref_mlm15", epoch=2, global_step=total_steps)

    eval_json = out_dir / "runs" / "test_stagec_final_eval.json"
    eval_sha = out_dir / "runs" / "test_stagec_final_eval.json.sha256"
    eval_cache = out_dir / "eval_cache" / "test_stagec_final_eval"
    assert not eval_json.exists()
    assert not is_head_to_head_eval_verified(eval_json)

    # Create a CLI-managed completed run directory using toy spec defaults (`d_model=64, n_layers=2` -> match CLI `toy`)
    cli_out_dir = tmp_path / "cli_stagec_out"
    cli_run_id = "test_cli_completed_stagec_l0"
    base_cli_args = [
        "--run-id",
        cli_run_id,
        "--pool-type",
        "hetero_synthetic",
        "--arch-family",
        "isd_champion_moe_attnres_se3",
        "--scale-tier",
        "toy",
        "--max-seq-len",
        "512",
        "--level",
        "L0",
        "--epochs",
        "2",
        "--milestone-epochs",
        "2",
        "--global-batch-size",
        "8",
        "--micro-batch-size",
        "4",
        "--precision",
        "fp32",
        "--max-eval-sequences",
        "4",
        "--hetero-bundle-dir",
        str(mini_hetero_bundle),
        "--output-dir",
        str(cli_out_dir),
        "--device",
        "cpu",
    ]
    # Run training to completion WITHOUT `--final-eval-json` first so training is already at `completed_step == total_steps`
    monkeypatch.setattr(trainer_mod, "compute_epistasis_step_loss", orig_step_loss)
    assert cli_main(base_cli_args) == 0
    assert trainer_mod.is_epistasis_run_completed(cli_out_dir / "runs", cli_run_id)
    assert not eval_json.exists()

    toy_cli_spec = build_toy_arena_spec("isd_champion_moe_attnres_se3", max_seq_len=512)
    save_wsd_fork_checkpoint(
        ref_mlm_ckpt,
        PanModalArenaModel(toy_cli_spec),
        source_run_id="ref_mlm15_toy",
        epoch=2,
        global_step=total_steps,
    )

    # Now spy on `compute_epistasis_step_loss` again: 0 training steps may run when `--final-eval-json` is added!
    step_loss_calls = 0
    monkeypatch.setattr(trainer_mod, "compute_epistasis_step_loss", _counted_step_loss)

    stagec_cli_args = [
        *base_cli_args,
        "--final-eval-json",
        str(eval_json),
        "--final-eval-id",
        "test_stagec_final_eval",
        "--final-eval-l0-label",
        "l0_midtrain_test",
        "--final-eval-mlm15-checkpoint",
        str(ref_mlm_ckpt),
        "--final-eval-mlm15-label",
        "main_mlm_15",
        "--final-eval-cache-dir",
        str(eval_cache),
    ]
    assert cli_main(stagec_cli_args) == 0
    assert step_loss_calls == 0
    assert is_head_to_head_eval_verified(eval_json)
    eval_doc = json.loads(eval_json.read_text(encoding="utf-8"))
    assert eval_doc["status"] == "complete"
    assert set(eval_doc["models"].keys()) == {"l0_midtrain_test", "main_mlm_15"}
    assert eval_sha.read_text(encoding="utf-8").strip().split()[0] == sha256_file(eval_json)

    # Corrupt `eval.json.sha256` and confirm `run_epistasis_arena.py` detects it, re-runs StageC, and heals the receipt!
    eval_sha.write_text("0" * 64 + f"  {eval_json.name}\n", encoding="utf-8")
    assert not is_head_to_head_eval_verified(eval_json)
    assert cli_main(stagec_cli_args) == 0
    assert step_loss_calls == 0
    assert is_head_to_head_eval_verified(eval_json)
    assert eval_sha.read_text(encoding="utf-8").strip().split()[0] == sha256_file(eval_json)


def test_converged_l0_50mlm15_puregeom_masking_aux_geom_and_resume_determinism(
    mini_hetero_bundle: Path,
    tmp_path: Path,
) -> None:
    """Verify converged Stage-3 recipe `L0_50MLM15_PureGeom`:
      1. 50/50 deterministic per-(step, sample) split between standard `MLM-15%` and `L0_PureGeom` `(0, 15%]`;
      2. Exact `(0, 15%]` spatial 3D pocket-clustered masking when 3D coords are present (and sequence-local
         patch fallback when pure-sequence), with L1/L2/L3 perturbations strictly forbidden;
      3. Full-strength `aux_geom` burial + long-range contact supervision (`aux_cooldown_scale == 1.0`);
      4. Bit-exact training reproducibility across mid-epoch Spot preemption & checkpoint resume.
    """
    from src.infosd.epistasis_specialization import (
        CANONICAL_STAGE3_EPISTASIS_LEVEL,
        build_canonical_stage3_epistasis_run_spec,
        sample_low_mask_positions,
    )

    cfg = EpistasisObjectiveConfig.converged_stage3_recipe()
    assert cfg.level == CANONICAL_STAGE3_EPISTASIS_LEVEL == "L0_50MLM15_PureGeom"
    assert cfg.mlm15_anchor_prob == pytest.approx(0.50)
    assert cfg.mlm15_mask_prob == pytest.approx(0.15)
    assert cfg.pocket_cluster_prob == pytest.approx(1.0)
    assert cfg.preserve_full_aux_geom is True
    assert cfg.is_pure_l0 is True
    assert cfg.is_converged_stage3_recipe is True
    assert cfg.uses_deprecated_ablation is False

    # Round-trip dict serialization
    cfg_rt = EpistasisObjectiveConfig.from_dict(cfg.to_dict())
    assert cfg_rt == cfg

    # Negative-path guardrails: L0_50MLM15_PureGeom strictly forbids L1/L2/L3 perturbations
    for bad_kw in (
        {"enable_l2_path_sym": True},
        {"enable_l3_pocket_geom_soften": True},
        {"enable_l3_continuous_moe": True},
        {"enable_l1_multipocket": True},
    ):
        with pytest.raises(ValueError, match="forbids L1/L2/L3"):
            EpistasisObjectiveConfig(level="L0_50MLM15_PureGeom", **bad_kw)

    assert EpistasisObjectiveConfig(level="L2", enable_l2_path_sym=True).uses_deprecated_ablation is True
    assert EpistasisObjectiveConfig(level="L3", enable_l3_continuous_moe=True).uses_deprecated_ablation is True

    # 1 & 2. Per-(step, sample) 50/50 determinism & exact `(0, 15%]` 3D pocket clustering
    seq_len = 64
    k_max = int(math.floor(0.15 * seq_len))  # 9
    coords_64 = _make_helical_coords(seq_len)  # [1, 64, 3]
    ca_np = coords_64[0].numpy()

    n_draws = 200
    valid_batch = torch.ones((n_draws, seq_len), dtype=torch.bool)
    coords_batch = coords_64.expand(n_draws, -1, -1).clone()
    sample_ids = list(range(100, 100 + n_draws))

    mask_a, w_a, _, modes_a = sample_epistasis_mask_batch(
        valid_batch,
        cfg=cfg,
        coords_xyz=coords_batch,
        seed=20261209,
        global_step=7,
        sample_ids=sample_ids,
        return_row_modes=True,
    )
    # Reverse sample ordering in batch: per-(step, sample) draws must stay 100% identical per sample_id!
    mask_rev, w_rev, _, modes_rev = sample_epistasis_mask_batch(
        valid_batch,
        cfg=cfg,
        coords_xyz=coords_batch,
        seed=20261209,
        global_step=7,
        sample_ids=list(reversed(sample_ids)),
        return_row_modes=True,
    )
    assert torch.equal(mask_a, torch.flip(mask_rev, dims=[0]))
    assert torch.allclose(w_a, torch.flip(w_rev, dims=[0]), atol=1.0e-7)
    assert modes_a == list(reversed(modes_rev))

    n_mlm = sum(1 for m in modes_a if m == "mlm15_anchor")
    n_pkt = sum(1 for m in modes_a if m == "l0_pure_geom_pocket")
    assert n_mlm + n_pkt == n_draws
    assert 0.40 <= (float(n_mlm) / float(n_draws)) <= 0.60

    mlm_diameters: list[float] = []
    pkt_diameters: list[float] = []
    for row_i, mode_tag in enumerate(modes_a):
        pos_i = torch.nonzero(mask_a[row_i], as_tuple=False).squeeze(-1).numpy()
        m_cnt = int(pos_i.size)
        assert m_cnt >= 1
        if mode_tag == "l0_pure_geom_pocket":
            # Exact (0, 15%] low-mask bound
            assert 1 <= m_cnt <= k_max
        if m_cnt >= 2:
            sub_xyz = ca_np[pos_i]
            dmat = np.linalg.norm(sub_xyz[:, None, :] - sub_xyz[None, :, :], axis=-1)
            iu, ju = np.triu_indices(m_cnt, k=1)
            mean_d = float(np.mean(dmat[iu, ju]))
            if mode_tag == "l0_pure_geom_pocket":
                pkt_diameters.append(mean_d)
            else:
                mlm_diameters.append(mean_d)

    # 3D pocket-clustered draws must be tightly spatially localized compared to global MLM-15% draws
    assert float(np.mean(pkt_diameters)) < 0.60 * float(np.mean(mlm_diameters))

    # Pure-sequence fallback (`ca_row=None`) also stays strictly inside `(0, 15%]`
    for s_i in range(40):
        chosen_pure, mode_pure = sample_low_mask_positions(
            np.arange(seq_len, dtype=np.int64),
            cfg=cfg,
            ca_row=None,
            seed=20261209,
            step=3,
            sample_idx=s_i,
        )
        assert mode_pure in ("mlm15_anchor", "l0_pure_geom_pocket")
        if mode_pure == "l0_pure_geom_pocket":
            assert 1 <= int(chosen_pure.size) <= k_max

    # 3. Full-strength `aux_geom` supervision even during WSD cooldown (`in_cooldown=True, lr_scale=0.35`)
    spec = build_toy_arena_spec(
        "isd_champion_moe_attnres_se3",
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=128,
        max_seq_len=512,
    )
    torch.manual_seed(20261225)
    model = PanModalArenaModel(spec).train()
    bsz_g = 16
    tgt_g = torch.randint(0, VOCAB_AA, (bsz_g, 32), dtype=torch.long)
    val_g = torch.ones((bsz_g, 32), dtype=torch.bool)
    ncaco_g = torch.randn((bsz_g, 32, 4, 3), dtype=torch.float32) * 4.5
    loss_g, metrics_g = compute_epistasis_step_loss(
        model,
        tgt_g,
        val_g,
        cfg=cfg,
        precision="fp32",
        coords_ncaco=ncaco_g,
        lr_scale=0.35,
        in_cooldown=True,
        seed=20261225,
        global_step=5,
        sample_ids=list(range(bsz_g)),
    )
    assert torch.isfinite(loss_g)
    assert metrics_g.get("aux_geom_loss", 0.0) > 0.0
    assert metrics_g.get("aux_cooldown_scale") == pytest.approx(1.0)
    assert "l2_sym_loss" not in metrics_g
    assert int(metrics_g["n_mlm15_anchor_rows"] + metrics_g["n_low_mask_rows"]) == bsz_g

    # 4. Bit-exact checkpoint resume reproducibility for Stage-3 WSD fork `L0_50MLM15_PureGeom`
    fork_p = tmp_path / "base_steady.wsd_fork.pt"
    save_wsd_fork_checkpoint(fork_p, PanModalArenaModel(spec), source_run_id="steady_mlm15", epoch=4, global_step=16)

    spec_uninterrupted = build_canonical_stage3_epistasis_run_spec(
        run_id="test_conv_stage3_uninterrupted",
        model_spec=spec,
        fork_checkpoint_name=fork_p.name,
        pool_type="hetero_synthetic",
        epochs=2,
        milestone_epochs=(2,),
        global_batch_size=8,
        micro_batch_size=4,
        precision="fp32",
        eval_track="3d_cond",
        max_eval_sequences=4,
        seed=20261230,
    )
    spec_resumed = build_canonical_stage3_epistasis_run_spec(
        run_id="test_conv_stage3_resumed",
        model_spec=spec,
        fork_checkpoint_name=fork_p.name,
        pool_type="hetero_synthetic",
        epochs=2,
        milestone_epochs=(2,),
        global_batch_size=8,
        micro_batch_size=4,
        precision="fp32",
        eval_track="3d_cond",
        max_eval_sequences=4,
        seed=20261230,
    )

    dir_a = tmp_path / "conv_uninterrupted"
    rec_a = run_epistasis_training(
        spec_uninterrupted,
        output_dir=dir_a,
        fork_checkpoint=fork_p,
        hetero_bundle_dir=mini_hetero_bundle,
        device="cpu",
    )
    assert rec_a["status"] == "complete"

    dir_b = tmp_path / "conv_resumed"
    rec_b_pre = run_epistasis_training(
        spec_resumed,
        output_dir=dir_b,
        fork_checkpoint=fork_p,
        hetero_bundle_dir=mini_hetero_bundle,
        device="cpu",
        simulate_preempt_after_global_step=2,
    )
    assert rec_b_pre["status"] == "preempted"
    rec_b = run_epistasis_training(
        spec_resumed,
        output_dir=dir_b,
        fork_checkpoint=fork_p,
        hetero_bundle_dir=mini_hetero_bundle,
        device="cpu",
    )
    assert rec_b["status"] == "complete"
    assert rec_b["resumed_from_checkpoint"] is True

    sd_a = torch.load(dir_a / "checkpoints" / f"{spec_uninterrupted.run_id}.pt", map_location="cpu", weights_only=False)[
        "model_state_dict"
    ]
    sd_b = torch.load(dir_b / "checkpoints" / f"{spec_resumed.run_id}.pt", map_location="cpu", weights_only=False)[
        "model_state_dict"
    ]
    for k_name in sd_a:
        torch.testing.assert_close(sd_a[k_name], sd_b[k_name], atol=1.0e-6, rtol=1.0e-6)


def test_wetlab_enzyme_screening_metrics_and_assay_classifier() -> None:
    """Verify wet-lab multi-site enzyme screening metrics:
      - `is_wetlab_enzyme_activity_assay` on `TrpB`, `TEM-1` (`BLAT`), `His3` (`HIS7`), vs `Tsuboyama_2023`;
      - Strictly signed Spearman (`signed_spearman_rho` never applies `abs()`);
      - `top_24_hit_rate` & `top_96_hit_rate` (`top10pct` and `beneficial_over_wt`), graceful `N < 96` / `N < 24`;
      - `ndcg_at_10pct` and `compensatory_sign_epistasis_recall`.
    """
    from src.infosd.epistasis_specialization import (
        evaluate_wetlab_enzyme_screening_metrics,
        is_wetlab_enzyme_activity_assay,
    )

    assert is_wetlab_enzyme_activity_assay({"dms_id": "TRPB_THEMA_Johnston_2024", "coarse_selection_type": "OrganismalFitness"})
    assert is_wetlab_enzyme_activity_assay({"dms_id": "BLAT_ECOLX_Stiffler_2015", "molecule_name": "Beta-lactamase TEM-1"})
    assert is_wetlab_enzyme_activity_assay({"dms_id": "HIS7_YEAST_Pokusaeva_2019", "coarse_selection_type": "OrganismalFitness"})
    assert is_wetlab_enzyme_activity_assay({"dms_id": "PHOT_CHLRE_Chen_2023", "coarse_selection_type": "Activity"})
    assert not is_wetlab_enzyme_activity_assay({"dms_id": "PIN1_HUMAN_Tsuboyama_2023_1I6C", "coarse_selection_type": "Stability"})

    wt_seq = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY"
    y_wt = 1.0
    rng = np.random.Generator(np.random.PCG64(20261231))

    # Build N = 120 multi-mutants with 8 single-mutant deleterious anchor alleles + 10 planted compensatory multi-mutants
    sites = (1, 4, 7, 10, 13, 16, 19, 22)
    mut_ch = {p: AA20[(AA20.index(wt_seq[p]) + 4) % VOCAB_AA] for p in sites}
    single_acts: dict[str, float] = {}
    for p in sites:
        tok_1 = f"{wt_seq[p]}{p + 1}{mut_ch[p]}"
        single_acts[tok_1] = 0.55  # Every constituent single mutation is deleterious (< y_wt = 1.0, Delta y_i = -0.45 <= 0)!

    all_triples = list(itertools.combinations(sites, 3))  # 56 triples
    all_quads = list(itertools.combinations(sites, 4))[:64]  # 64 quads -> total N = 120 >= 96
    combos = all_triples + all_quads
    assert len(combos) == 120

    mut_strs = [
        ":".join(f"{wt_seq[p]}{p + 1}{mut_ch[p]}" for p in sub)
        for sub in combos
    ]
    true_y = rng.uniform(0.15, 0.85, size=120)
    # Plant 12 strong compensatory enzyme multi-mutants (y_multi > y_WT = 1.0 despite all singles = 0.55 < 1.0!)
    comp_idxs = [0, 3, 7, 12, 19, 25, 41, 58, 73, 88, 102, 115]
    for rank_offset, c_i in enumerate(comp_idxs):
        true_y[c_i] = 1.45 + 0.08 * float(12 - rank_offset)

    # Epistasis-aware model score correlates positively and places compensatory variants at top
    epi_scores = true_y + rng.normal(0.0, 0.03, size=120)
    m_good = evaluate_wetlab_enzyme_screening_metrics(
        epi_scores,
        true_y,
        y_wt=y_wt,
        wt_sequence=wt_seq,
        mutant_specs=mut_strs,
        single_mutant_activities=single_acts,
        positive_score_threshold=y_wt,
    )
    assert m_good["signed_spearman_rho"] > 0.90
    assert m_good["ndcg_at_10pct"] > 0.92
    assert m_good["top_24_hit_rate"] is not None and m_good["top_24_hit_rate"] >= 0.45
    assert m_good["top_96_hit_rate"] is not None and m_good["top_96_hit_rate"] >= 0.12
    assert m_good["top_24_beneficial_over_wt_hit_rate"] == pytest.approx(12.0 / 24.0)
    assert m_good["n_true_compensatory_sign_epistasis"] == 12
    assert m_good["compensatory_sign_epistasis_recall"] == pytest.approx(1.0)
    assert m_good["compensatory_recall_positive_pred"] == pytest.approx(1.0)

    # Strictly signed check: inverted predictions MUST yield negative Spearman (NEVER abs()) and ~0 top-24 hits!
    m_inv = evaluate_wetlab_enzyme_screening_metrics(
        -epi_scores,
        true_y,
        y_wt=y_wt,
        wt_sequence=wt_seq,
        mutant_specs=mut_strs,
        single_mutant_activities=single_acts,
        positive_score_threshold=y_wt,
    )
    assert m_inv["signed_spearman_rho"] < -0.90
    assert m_inv["top_24_hit_rate"] == pytest.approx(0.0)
    assert m_inv["compensatory_sign_epistasis_recall"] == pytest.approx(0.0)
    assert m_inv["ndcg_at_10pct"] < 0.35

    # Graceful N < 96 handling (N = 40 -> top_24 reported, top_96 is None with effective_k == 40)
    m_40 = evaluate_wetlab_enzyme_screening_metrics(epi_scores[:40], true_y[:40], y_wt=y_wt)
    assert m_40["top_24_hit_rate"] is not None
    assert m_40["top_96_hit_rate"] is None
    assert m_40["top_96_beneficial_over_wt_hit_rate"] is None
    assert m_40["top_96_effective_k"] == 40
    assert m_40["plate_96"]["is_truncated_below_k"] is True
    assert m_40["plate_96"]["effective_k_top10pct_hit_rate"] is not None

    # Graceful N < 24 handling (N = 12 -> both strict top_24 and top_96 are None with effective_k == 12)
    m_12 = evaluate_wetlab_enzyme_screening_metrics(epi_scores[:12], true_y[:12], y_wt=y_wt)
    assert m_12["top_24_hit_rate"] is None
    assert m_12["top_96_hit_rate"] is None
    assert m_12["top_24_effective_k"] == 12


def test_end_to_end_wetlab_enzyme_round1_to_high_order_closed_loop(tmp_path: Path) -> None:
    """End-to-end verification of `run_wetlab_enzyme_round1_to_high_order_workflow` (& CLI):
      `WT 3D active pocket + homolog MSA (<99% identity filter) + Round-1 (24/96) single/double labels`
      -> `3..8` higher-order multi-mutant Eq. (5) + Eq. (6) GP + `g_theta` extrapolation & UCB plate ranking,
      recovering planted compensatory enzyme multi-mutants far above single-mutant additive baselines.
    """
    from scripts.epistasis_specialization.run_wetlab_enzyme_workflow import (
        main as wetlab_cli_main,
    )
    from src.infosd.epistasis_specialization import (
        prepare_filtered_homolog_msa_context,
        run_wetlab_enzyme_round1_to_high_order_workflow,
    )

    torch.manual_seed(20261215)
    rng = np.random.Generator(np.random.PCG64(20261215))

    # 1. Verify strict >=99% self-homolog MSA filtering (exact WT + 99% 1-mismatch on L=100 excluded!)
    wt_100 = ("ACDEFGHIKLMNPQRSTVWY" * 5)[:100]
    near_99 = "V" + wt_100[1:]  # 99 / 100 = 99.0% identity -> MUST be excluded!
    true_hom_1 = ("VCDKFGHIRLMNPQRSAVWY" * 5)[:100]  # 80% identity -> retained
    true_hom_2 = ("ICDRFGHIKLMNPQESTVWF" * 5)[:100]  # 80% identity -> retained
    _, _, msa_check = prepare_filtered_homolog_msa_context(
        wt_100,
        [wt_100, near_99, true_hom_1, true_hom_2],
        max_homologs=4,
        max_identity=0.99,
    )
    assert msa_check["n_excluded_self_or_ge_99pct_id"] == 2
    assert msa_check["n_retained_homologs"] == 2
    assert msa_check["max_retained_identity"] < 0.99

    # 2. Construct a 48-residue folded 3D enzyme active-site system with 4 compensatory catalytic/steric pairs
    seq_len = 48
    wt_seq = ("ACDEFGHIKLMNPQRSTVWY" * 3)[:seq_len]
    wt_tok = np.array([AA20.index(c) for c in wt_seq], dtype=np.int64)
    coords_48 = _make_helical_coords(seq_len)[0].numpy()  # [48, 3]

    # 8 active-pocket positions forming 4 coupled compensatory pairs (p_a, p_b) + 2 additive distractors
    pocket_sites = (4, 5, 10, 11, 16, 17, 22, 23)
    distractor_sites = (30, 36)
    all_engineered_sites = pocket_sites + distractor_sites
    mut_aa_id = {p: (int(wt_tok[p]) + 5) % VOCAB_AA for p in all_engineered_sites}

    comp_pairs = ((4, 5), (10, 11), (16, 17), (22, 23))
    single_latent: dict[int, float] = {
        4: -1.15,
        5: -1.10,
        10: -1.05,
        11: -1.20,
        16: -0.95,
        17: -1.00,
        22: -0.90,
        23: -1.05,
        30: 0.45,   # deceptive mildly positive single mutant that clashes at higher order!
        36: 0.40,   # deceptive mildly positive single mutant that clashes at higher order!
    }
    pair_coupling: dict[tuple[int, int], float] = {
        (4, 5): 3.30,     # net pair gain = +1.05 > 0 despite both singles < -1.1!
        (10, 11): 3.25,   # net pair gain = +1.00 > 0
        (16, 17): 2.95,   # net pair gain = +1.00 > 0
        (22, 23): 2.95,   # net pair gain = +1.00 > 0
        (30, 36): -2.40,  # antagonistic clash between the two greedy single winners!
    }

    def _true_enzyme_activity(mut_positions: tuple[int, ...]) -> float:
        s_set = set(mut_positions)
        z = sum(single_latent[p] for p in mut_positions)
        for (pa, pb), j_val in pair_coupling.items():
            if pa in s_set and pb in s_set:
                z += j_val
        # Synergistic 4-site catalytic pocket bonus when >= 2 compensatory pairs co-assemble
        n_intact_pairs = sum(1 for pa, pb in comp_pairs if pa in s_set and pb in s_set)
        if n_intact_pairs >= 2:
            z += 0.55 * float(n_intact_pairs - 1)
        if (30 in s_set or 36 in s_set) and len(s_set) >= 3:
            z -= 0.90 * float((30 in s_set) + (36 in s_set))
        # Monotonic 2-state Boltzmann catalytic rate k_cat / K_M
        return float(0.10 + 2.90 / (1.0 + math.exp(-(z + 0.25))))

    y_wt = _true_enzyme_activity(())

    # Build homologous enzyme MSA sequences displaying co-evolved compensatory pocket pairs (<85% identity to WT)
    msa_homologs: list[str] = [wt_seq]  # include WT self-copy to verify workflow filters it out!
    scaffold_positions = [i for i in range(seq_len) if i not in set(all_engineered_sites)]
    for h_i in range(6):
        h_tok = wt_tok.copy()
        # Activate 2 or 3 co-evolved compensatory pairs in natural homologs
        for p_idx, (pa, pb) in enumerate(comp_pairs):
            if (h_i + p_idx) % 2 == 0:
                h_tok[pa] = mut_aa_id[pa]
                h_tok[pb] = mut_aa_id[pb]
        # Mutate 10 neutral scaffold sites so homolog identity is ~75% (< 99%)
        drift_sites = rng.choice(scaffold_positions, size=10, replace=False)
        for ds in drift_sites.tolist():
            h_tok[int(ds)] = (int(h_tok[int(ds)]) + h_i + 2) % VOCAB_AA
        msa_homologs.append("".join(AA20[int(t)] for t in h_tok))

    # Specialize a compact PanModalArenaModel via converged `L0_50MLM15_PureGeom` on co-evolved pocket homologs
    spec = build_toy_arena_spec(
        "isd_champion_moe_attnres_se3",
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=128,
        max_seq_len=128,
    )
    model = PanModalArenaModel(spec).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1.0e-2)
    cfg_conv = EpistasisObjectiveConfig.converged_stage3_recipe()

    # Build 24 natural-like active homologs from the biophysical landscape (strictly k <= 2 variants + scaffold drift:
    # intact compensatory pairs AND active single-site variants 30/36, zero k >= 3 test combinations!)
    active_low_order_motifs: list[tuple[int, ...]] = [
        (),
        (4, 5),
        (10, 11),
        (16, 17),
        (22, 23),
        (30,),
        (36,),
    ]
    train_seqs = []
    for rep in range(24):
        row = wt_tok.copy()
        motif = active_low_order_motifs[rep % len(active_low_order_motifs)]
        for p_m in motif:
            row[p_m] = mut_aa_id[p_m]
        drift = rng.choice(scaffold_positions, size=4, replace=False)
        for ds in drift.tolist():
            row[int(ds)] = (int(row[int(ds)]) + rep + 1) % VOCAB_AA
        train_seqs.append(row)
    tgt_tr = torch.from_numpy(np.stack(train_seqs, axis=0)).to(dtype=torch.long)
    val_tr = torch.ones_like(tgt_tr, dtype=torch.bool)
    xyz_tr = torch.from_numpy(coords_48).unsqueeze(0).expand(24, -1, -1).clone()
    hom_ids_1, hom_val_1, _ = prepare_filtered_homolog_msa_context(
        wt_seq,
        msa_homologs,
        max_homologs=spec.max_homologs,
        max_identity=0.99,
    )
    assert hom_ids_1 is not None and hom_val_1 is not None
    hom_ids_tr = hom_ids_1.expand(24, -1, -1).clone()
    hom_val_tr = hom_val_1.expand(24, -1).clone()

    for step_idx in range(1, 21):
        opt.zero_grad()
        loss_s, _ = compute_epistasis_step_loss(
            model,
            tgt_tr,
            val_tr,
            cfg=cfg_conv,
            precision="fp32",
            coords_xyz=xyz_tr,
            homolog_ids=hom_ids_tr,
            homolog_valid=hom_val_tr,
            seed=20261215,
            global_step=step_idx,
            sample_ids=list(range(24)),
        )
        loss_s.backward()
        opt.step()
    model.eval()

    def _to_mut_str(pos_tup: tuple[int, ...]) -> str:
        return ":".join(f"{wt_seq[p]}{p + 1}{AA20[mut_aa_id[p]]}" for p in sorted(pos_tup))

    # Round-1 wet-lab 24-well screening plate: 10 singles + 14 doubles (`k in {1, 2}` ONLY)
    r1_singles = [(p,) for p in all_engineered_sites]  # 10 singles
    r1_doubles = [
        (4, 5),
        (10, 11),
        (16, 17),
        (22, 23),
        (30, 36),
        (4, 10),
        (5, 11),
        (16, 22),
        (17, 23),
        (4, 30),
        (10, 36),
        (16, 30),
        (22, 36),
        (5, 16),
    ]  # 14 doubles -> total 24 Round-1 variants!
    round1_plate = [
        (_to_mut_str(sub), _true_enzyme_activity(sub))
        for sub in (r1_singles + r1_doubles)
    ]
    assert len(round1_plate) == 24

    # Held-out candidate library spanning higher orders `k = 3..8` (60 multi-mutants!)
    cand_subsets: list[tuple[int, ...]] = []
    # Planted compensatory higher-order winners (k = 4, 6, 8 intact pairs, plus k = 3, 5, 7 partial+intact pairs)
    planted_comp_subsets = [
        (4, 5, 10, 11),                        # k = 4 (2 compensatory pairs)
        (4, 5, 16, 17),                        # k = 4
        (10, 11, 22, 23),                      # k = 4
        (16, 17, 22, 23),                      # k = 4
        (4, 5, 10, 11, 16, 17),                # k = 6 (3 compensatory pairs)
        (4, 5, 10, 11, 22, 23),                # k = 6
        (4, 5, 16, 17, 22, 23),                # k = 6
        (10, 11, 16, 17, 22, 23),              # k = 6
        (4, 5, 10, 11, 16, 17, 22, 23),        # k = 8 (all 4 compensatory pairs!)
        (4, 5, 10, 11, 16),                    # k = 5
        (4, 5, 10, 11, 16, 17, 22),            # k = 7
    ]
    cand_subsets.extend(planted_comp_subsets)

    # Add non-compensatory / broken-pair / greedy-distractor combinations across k = 3..7 up to 60 candidates
    seen_subs = set(tuple(sorted(s)) for s in cand_subsets)
    for k_ord in (3, 4, 5, 6, 7):
        for comb in itertools.combinations(all_engineered_sites, k_ord):
            c_s = tuple(sorted(comb))
            if c_s not in seen_subs:
                seen_subs.add(c_s)
                cand_subsets.append(c_s)
            if len(cand_subsets) >= 60:
                break
        if len(cand_subsets) >= 60:
            break
    assert len(cand_subsets) == 60
    orders_present = {len(s) for s in cand_subsets}
    assert orders_present == {3, 4, 5, 6, 7, 8}

    cand_mut_strs = [_to_mut_str(s) for s in cand_subsets]
    cand_true_y = np.array([_true_enzyme_activity(s) for s in cand_subsets], dtype=np.float64)

    wf_res = run_wetlab_enzyme_round1_to_high_order_workflow(
        model,
        wt_seq,
        round1_plate,
        cand_mut_strs,
        y_wt=y_wt,
        coords_xyz=coords_48,
        active_pocket_residues=pocket_sites,
        homolog_msa_sequences=msa_homologs,
        candidate_true_activities=cand_true_y,
        candidate_order_bounds=(3, 8),
        ucb_beta=0.5,
        precision="fp32",
        seed=20261215,
    )

    assert wf_res.track == "joint_3d_homolog"
    assert wf_res.msa_context_summary["n_excluded_self_or_ge_99pct_id"] == 1  # WT self-copy excluded!
    assert wf_res.msa_context_summary["n_retained_homologs"] == spec.max_homologs
    assert wf_res.msa_context_summary["max_retained_identity"] < 0.99

    assert len(wf_res.top_24_plate) == 24
    assert wf_res.top_24_plate[0]["plate_24_well"] == "A01"
    assert wf_res.top_24_plate[23]["plate_24_well"] == "D06"
    assert len(wf_res.top_96_plate) == 60
    for entry in wf_res.top_24_plate:
        assert 3 <= int(entry["mutation_order"]) <= 8
        assert entry["epistemic_uncertainty_sigma"] > 0.0
        assert entry["ucb_score"] == pytest.approx(
            entry["predicted_activity_mu"] + 0.5 * entry["epistemic_uncertainty_sigma"],
            abs=1.0e-7,
        )
        assert entry["pocket_distance_summary"]["min_dist_to_active_pocket_angstrom"] is not None

    assert wf_res.evaluation is not None
    ev_ucb = wf_res.evaluation["epistatic_gp_ucb"]
    ev_mean = wf_res.evaluation["epistatic_gp_mean"]
    ev_add_blz = wf_res.evaluation["single_mutant_additive_boltzmann"]
    ev_add_emp = wf_res.evaluation["empirical_single_additive_sum"]

    # Planted compensatory 3..8-mutants have deleterious singles (< y_wt), so single-mutant additive
    # baselines fail while Eq. (5) + Eq. (6) GP + g_theta recovers them cleanly!
    assert ev_ucb["n_true_compensatory_sign_epistasis"] >= 8
    assert ev_ucb["signed_spearman_rho"] > ev_add_blz["signed_spearman_rho"] + 0.20
    assert ev_mean["signed_spearman_rho"] > ev_add_emp["signed_spearman_rho"] + 0.20
    assert ev_ucb["top_24_beneficial_over_wt_hit_rate"] > ev_add_blz["top_24_beneficial_over_wt_hit_rate"]
    assert ev_ucb["compensatory_sign_epistasis_recall"] > ev_add_blz["compensatory_sign_epistasis_recall"] + 0.30
    assert ev_ucb["compensatory_sign_epistasis_recall"] >= 0.70

    # Also verify CLI `run_wetlab_enzyme_workflow.py` produces a SHA-256-verified plate design receipt
    ckpt_wf = tmp_path / "specialized_enz.wsd_fork.pt"
    save_wsd_fork_checkpoint(ckpt_wf, model, source_run_id="enz_l0_50mlm15", epoch=1, global_step=28)
    inp_json = tmp_path / "wetlab_input.json"
    out_json = tmp_path / "wetlab_plate_receipt.json"
    inp_json.write_text(
        json.dumps(
            {
                "wt_sequence": wt_seq,
                "y_wt": y_wt,
                "coords_xyz": coords_48.tolist(),
                "active_pocket_residues": list(pocket_sites),
                "homolog_msa_sequences": msa_homologs,
                "round1_variants": [[m, y] for m, y in round1_plate],
                "candidate_variants": cand_mut_strs,
                "candidate_true_activities": cand_true_y.tolist(),
            }
        ),
        encoding="utf-8",
    )
    rc_wf = wetlab_cli_main(
        [
            "--checkpoint",
            str(ckpt_wf),
            "--arch-family",
            "isd_champion_moe_attnres_se3",
            "--scale-tier",
            "toy",
            "--max-seq-len",
            "128",
            "--input-json",
            str(inp_json),
            "--ucb-beta",
            "0.5",
            "--precision",
            "fp32",
            "--device",
            "cpu",
            "--out-json",
            str(out_json),
        ]
    )
    assert rc_wf == 0
    assert out_json.is_file() and out_json.with_name("wetlab_plate_receipt.json.sha256").is_file()
    wf_doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert wf_doc["status"] == "complete"
    assert len(wf_doc["workflow"]["top_24_plate"]) == 24
    assert_no_forbidden_infra_strings(wf_doc, label="wetlab_cli_receipt")
