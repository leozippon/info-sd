# InfoSD Architectural and Experimental Overview

`InfoSD` develops and tests the Information Supply–Demand Theory of Protein Foundation Models ([foundational-plm-theory.md](foundational-plm-theory.md)) and its mid-training specialization framework for downstream protein tasks ([downstream-plm-design.md](downstream-plm-design.md)). Likelihood ranking, frozen-representation probing, and sequence generation evaluate distinct physical quantities and remain strictly separate across the theory, codebase, and experimental receipts.

## Theoretical Framework

Foundation model pretraining balances corpus information demand against effective parameter and conditional supply in global bits ([foundational-plm-theory.md](foundational-plm-theory.md), Chapters 1–4):

$$
c P + B_{\mathrm{ext}} \;\longleftrightarrow\; \underbrace{K_{\mathrm{global}} + K_{\mathrm{cluster}}}_{K_{\mathrm{reuse}}} + K_{\mathrm{instance}} \;=\; K
$$

- **Demand (`bits`)**: Reusable structural and evolutionary rules split into fold-spanning grammar $K_{\mathrm{global}}$ and cluster-specific constraints $K_{\mathrm{cluster}} = A\bigl(\sum_{m=1}^{M} s(n_m)\bigr)^{\alpha}$, where $s(n) \in [0, 1]$ is the intra-cluster saturation degree ($s(1) = 0$) and $\alpha \in (0, 1]$ captures cross-cluster motif sharing, alongside non-transferable instance noise $K_{\mathrm{instance}} = O(N)$. Reusable demand is measured directly via Prequential MDL codelength integration, $K_{\mathrm{reuse}} = \int_{0}^{D} \bigl(L(u) - L(D)\bigr)\,du$.
- **Supply (`bits` and `bits/param`)**: Effective per-parameter capacity $c = D\,[H_0 - L_T]_+ / P$ is calibrated on incompressible random pools ($D H_0 \gg c_{\infty} P$), approaching an asymptotic ceiling $c_{\infty}$ that is invariant to parameter count $P$ under proportional internal module scaling within a model family, and supplemented by external conditional supply $B_{\mathrm{ext}}$ from 3D structure or homolog context.
- **Per-unit observables (`bits/res`)**: Against the uniform 20-amino-acid prior $H_0 = \log_2 20 \approx 4.3219$, three-tier holdout losses $L_T$ (training), $L_H$ (unseen homolog, seen cluster), and $L_F$ (unseen fold) decompose per-residue gain into $\Delta h_{\mathrm{global}} = H_0 - L_F$ (calibrated $\Delta h_{\mathrm{global}}^{\mathrm{cal}} = H_0 - L_F^{\mathrm{cal}}$), $\Delta h_{\mathrm{cluster}} = L_F - L_H$, $\Delta h_{\mathrm{instance}} = L_H - L_T$, and $\Delta h_{\mathrm{reuse}} = H_0 - L_H$. Convex scalar temperature scaling separates intrinsic unseen-fold entropy $L_F^{\mathrm{cal}}$ from logit miscalibration $\Delta_{\mathrm{cal}} = L_F - L_F^{\mathrm{cal}}$ (critical degradation threshold $\Delta_{\mathrm{cal}}^*$).
- **Supply–demand matching and dynamics**: The dimensionless supply–demand ratio $\eta = c P / [K_{\mathrm{reuse}} - B_{\mathrm{ext}}]_+$ determines the matched parameter scale $P^* = [K_{\mathrm{reuse}} - B_{\mathrm{ext}}]_+ / c$ at $\eta = 1$. Below $\eta = 1$, reusable gain grows logarithmically with effective supply, $\Delta h_{\mathrm{reuse}}(P) \propto \ln\min(cP, K_{\mathrm{reuse}})$. Across training epochs, the generalization time window $W = E_{\mathrm{mem}} / E_{\mathrm{gen}}$ separates fast reusable rule extraction from late instance memorization.

## Repository Architecture

| Directory | Responsibility |
| :--- | :--- |
| `src/infosd/core/` | Canonical `InfoSD` symbol contract (`notation.py`), single-source `MuonWithAdamW` optimizer (`optimizers.py`), Foldseek `3Di` and $SE(3)$ backbone geometry (`fold_geometry.py`, `pdb_utils.py`), atomic SHA-256 receipt I/O (`io.py`), amino-acid alphabet (`amino_acids.py`), and numerical precision policy (`precision_policy.py`) |
| `src/infosd/closed_loop/` | Closed-loop theoretical verification ([foundational-plm-theory.md](foundational-plm-theory.md), Chapter 6): strictly proportional Transformer ladder (`d = 32L`, `L = 1..20`, discrete `3Di` and $SE(3)$ pairwise distance-bias conditioning), block-step and 7-pass disjoint-mask Prequential MDL estimators, power-law and intra-cluster saturation solvers, random-pool $c_{\infty}$ calibration, and $\eta$-aligned training dynamics with multi-task probes |
| `src/infosd/synthetic_pool/` | Exact block-tree synthetic Hamiltonian pools (`100M`-token and tunable motif-sharing $\alpha \in \{0.5, 0.7, 1.0\}$ pools), prefix-invariant uniform random pools, and multi-Hamiltonian variable-length benchmarks |
| `src/infosd/architectures/` | Controlled architecture mechanisms across dense, depth-looped, depth-selective `AttnRes` / `mHC` residual routing, and sparse `MoE` capacity expansion |
| `src/infosd/supply_demand/` | Variable-length `NaturalBundle` corpus packing, fold-disjoint split verification, three-tier holdout and downstream `MegaScale` / `ProteinGym` / contact evaluators, distributed lease coordination, and live heartbeat watchdogs |
| `src/infosd/panmodal_arena/` | Full-corpus pan-modal flagship pretraining ([foundational-plm-theory.md](foundational-plm-theory.md), Chapter 7): document-packed `MoE + Block AttnRes + SE(3) + homolog + aux_geom` models, three-layer decontaminated megacorpus streaming, dual-track shard rotation, prequential first-pass demand tracking, and asynchronous milestone evaluation |
| `src/infosd/epistasis_specialization/` | Downstream mid-training specialization ([downstream-plm-design.md](downstream-plm-design.md), Chapter 8): parent-checkpoint continuation under realized-token budgets, low-mask + geometry mixed objectives, shared-order prefix-trie multi-mutant path integrals, and few-shot Boltzmann + GP epistasis extrapolation |
| `src/infosd/probing/` | Leak-free cross-validated layerwise linear and Ridge probes for stability ($\Delta\Delta G$), solvent burial $R^2$, and long-range contacts |
| `src/infosd/evolutionary_benchmark/` | Explicit single-family Profile, Potts pseudolikelihood, and GEMME baselines |
| `src/infosd/open_model_audit/` | Uniform 20-amino-acid evaluators and checkpoint adapters for external open-source causal, masked, diffusion, structure-conditioned, and homolog-conditioned protein language models |
| `scripts/` | Domain-classified CLI entry points (`closed_loop/`, `panmodal_arena/`, `epistasis_specialization/`, `probing/`, `cluster_ops/`) |
| `configs/closed_loop/` | Experiment configurations for demand measurement (`demand_measurement.json`), supply calibration (`supply_calibration.json`), and supply–demand alignment dynamics (`alignment_dynamics.json`) |
| `tests/` | CPU unit and multi-rank equivalence tests mirroring package roles (`closed_loop/`, `core/`, `architectures/`, `synthetic_pool/`, `panmodal_arena/`, `epistasis_specialization/`, `probing/`, `evolutionary_benchmark/`, `open_model_audit/`, `cluster_ops/`) |

## Verification Workflow

1. **Closed-Loop Theoretical Verification (`scripts/closed_loop/`)**:
   - Curated natural data (`build_curated_datasets.py`) constructs strictly decontaminated CATH and Pfam pools with zero metagenomic `OMG:` assembly buckets, two-layer unseen-fold (`DIAMOND < 30%` and `Foldseek TM < 0.50`) and unseen-homolog (`DIAMOND < 50%`) shields, real Foldseek `3Di` tokens and `CA` coordinates, and 3 mutually disjoint holdout sets per tier.
   - Controlled synthetic pools (`generate_synthetic_pools.py`) instantiate planted motif-sharing exponents $\alpha \in \{0.5, 0.7, 1.0\}$ alongside uniform random pools.
   - Pre-training short-run LR calibration (`calibrate_lr_grid.py`) anchors width-scaled learning rates for `Muon` and `AdamW` across proportional depths $L \in \{1..20\}$.
   - Demand Prequential MDL (`run_demand_prequential.py`) fits $K_{\mathrm{global}} + A_{n_0} M^{\alpha}$ on $M \le 64$ for blind $M = 512$ extrapolation, tests intra-cluster saturation $s(n)$ and $s(1) = 0$ at fixed $M = 64$, and measures 5-mode structural $B_{\mathrm{ext}}$.
   - Supply calibration (`run_supply_calibration.py`) measures $c_{\infty}$ across `AR`, `MLM-15%`, and `MDM` (`oa_uniform`) on unsaturated random pools ($D H_0 / P \ge 7\;\mathrm{bits/param}$), verifying scale, precision, weight-decay, and optimizer invariance across $L \in \{2..20\}$ (`0.11M–106.5M`).
   - Supply–demand alignment (`run_alignment_dynamics.py` and `analyze_closed_loop.py`) locks pre-registered $P^* = [K_{\mathrm{reuse}} - B_{\mathrm{ext}}]_+ / c$ from demand and supply receipts and evaluates six $(M \times \text{conditioning} \times \text{objective})$ groups across the 10-tier proportional grid $L \in \{1, 2, 3, 4, 5, 6, 8, 10, 13, 16\}$ (`15k–54.6M`, 60 runs) and $E \in \{0, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 40, 80, 150\}$ on three-tier losses, zero-shot `MegaScale` and `ProteinGym` mutation ranking, unseen-fold burial $R^2$ and contact probes, and low-temperature generation reproduction rate.
2. **Full-Corpus Pretraining and Downstream Adaptation (`scripts/panmodal_arena/`, `scripts/epistasis_specialization/`)**:
   - Scales the verified sizing and calibration principles to multi-node document-packed pretraining over the sealed dual-track megacorpus, asynchronous 4-GPU milestone evaluation, and branch-budgeted mid-training specialization for multi-mutant epistasis and enzyme engineering.
