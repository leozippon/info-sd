# InfoSD: An Information Supply-Demand Theory of Protein Language Models

This repository contains the theory specifications, `InfoSD-Bench` evaluation suite, controlled pretraining pipelines, prospective validation experiments, and experimental receipts accompanying the manuscript *An information supply-demand theory of protein language models*.

## Overview

Evolutionary reuse separates the predictive value of a protein constraint from the capacity required to represent it: a single constraint recurring across thousands of proteins can improve millions of predictions once learnt. Information Supply-Demand Theory (InfoSD) relates the information required to represent these reusable constraints to the effective capacity a model acquires during training and accesses at inference. It predicts when additional capacity favours transfer to unfamiliar folds, when gains concentrate within familiar families or individual sequences, and how small-scale measurements can guide model sizing before full-scale pretraining.

## Theory and canonical notation

InfoSD measures description demand and parameter supply in bits. Reusable demand is $K_{\mathrm{reuse}} = K_{\mathrm{global}} + K_{\mathrm{cluster}}$, and total demand is $K_{\mathrm{total}} = K_{\mathrm{reuse}} + K_{\mathrm{instance}}$. Cluster demand follows $K_{\mathrm{cluster}} = A(\sum_{m=1}^{M} s(n_m))^{\alpha}$, where $s(n_m)$ measures intra-cluster saturation. Parameter supply is $cP$, with matched scale $P^* = K_{\mathrm{reuse}}/c$ and dimensionless ratio $\eta = cP/K_{\mathrm{reuse}}$.

The three-tier likelihood benchmark measures training loss $L_T$, calibrated seen-cluster homolog loss $L_H^{\mathrm{cal}}$ and calibrated unseen-fold loss $L_F^{\mathrm{cal}}$ in bits per residue. Relative to $H_0 = \log_2 20$, the reductions are $\Delta h_{\mathrm{global}} = H_0 - L_F^{\mathrm{cal}}$, $\Delta h_{\mathrm{cluster}} = L_F^{\mathrm{cal}} - L_H^{\mathrm{cal}}$, $\Delta h_{\mathrm{reuse}} = H_0 - L_H^{\mathrm{cal}}$ and $\Delta h_{\mathrm{instance}} = [L_H^{\mathrm{cal}} - L_T]_+$. The calibration error is $\Delta_{\mathrm{cal}} = L_F - L_F^{\mathrm{cal}}$. See the [theory specification](docs/foundational-plm-theory.md) for the full notation.

## Key Empirical Results

- **Open-model audit (`76` protein models and `15` text controls)**: On UniRef50 (`60.31M` clusters, `17.28B` residues), cumulative prediction savings saturate near `27–29 Gbit` (`1,425` to `1.79 bits/param` across ESM-2 8M–15B). Distant-fold gain $\Delta h_{\mathrm{global}}$ plateaus beyond 650M while family-specific gain $\Delta h_{\mathrm{cluster}}$ continues to grow, and native sequence likelihoods rarely improve beyond explicit evolutionary controls (Profile, Potts, GEMME) across `201` ProteinGym assays.
- **Memorisation tracks transfer decline**: Aligning training trajectories by individual-sequence advantage $\Delta h_{\mathrm{individual}}$ explains `94.8%` of calibrated unseen-fold gain variance across autoregressive scales (`R² = 0.974–0.985` on synthetic pools). Crossing $\Delta_{\mathrm{cal}} > 0.25\;\mathrm{bits/res}$ coincides with `40–53%` final-layer burial geometry loss and high-identity (`>=90%`) generative copying.
- **Training objectives set the generalisation window and can reverse scaling**: Random-sequence ceilings $c_{\infty}$ (`2.98` AR, `0.70` MLM-15%, `0.47` MLM-30%, `0.27` MLM-50%/MDM bits/param) produce a nearly `22`-fold spread in the controlled generalisation window $W$ (`6.3` AR, `23.5` MLM-15%, `137.7` MDM). Consequently, a `4x` MoE capacity increase improves ProteinGym mutation ranking under MLM-15% (`0.1207 -> 0.1402`) while impairing it under AR (`0.0896 -> 0.0618`, $\Delta_{\mathrm{cal}}$ `0.233 -> 8.070`).
- **Readout, candidate selection, and structural information**: Linear probes on frozen representations recover abundance and stability signals overlooked by native likelihoods (`14/62` models). In low-identity generation (`<20%`), models' own likelihoods achieve `-14.1%` of oracle TM-score gain over random selection, whereas target-family Potts scoring recovers `+22.5%`. Continuous 3D coordinate reading recovers `+0.328 bits/res` over discrete structure tokens.
- **Prospective sizing of a `2.93B` model**: Extrapolating sublinear family demand ($K_{\mathrm{global}} = 28.53\;\mathrm{Mbit}$, $\alpha = 0.775$) from `500–2,000` families to `57,285` effective families (`1.05B` zero-leakage residues) guided a `2.93B`-parameter (`978M`-core) model. Across `14` epochs (`14.68B` tokens), unseen-fold gain $\Delta h_{\mathrm{global}}$ improved monotonically at all checkpoints (`0.3222 -> 0.4463`, $\Delta_{\mathrm{cal}} = 9.8\times 10^{-5}$, `0` training-match generations), outperforming four matched `14`-epoch empirical scaling-law controls (`155M` and `420M` AR, `182M` MLM, and `1.74B` iso-FLOP MLM).

## Repository Structure

```text
├── configs/
│   ├── capacity_scaling/              # Clustered benchmark study specifications
│   └── closed_loop/                   # Supply calibration and alignment specifications
├── docs/                              # Theory, downstream design, and architectural overview
├── src/infosd/
│   ├── architectures/                 # Looped, residual-routing, and sparse models
│   ├── capacity_scaling/              # Clustered benchmark training and scaling fits
│   ├── closed_loop/                   # Demand estimation, supply calibration, and alignment
│   ├── core/                          # Receipt I/O, notation, optimizers, and geometry
│   ├── epistasis_specialization/      # Downstream epistasis mid-training and readouts
│   ├── evolutionary_benchmark/        # Profile, Potts, and GEMME baselines
│   ├── open_model_audit/              # Open-model evaluators and checkpoint adapters
│   ├── panmodal_arena/                # Pan-modal pretraining and megacorpus streaming
│   ├── probing/                       # Layerwise stability and geometry probes
│   ├── supply_demand/                 # Three-tier holdouts and downstream evaluators
│   └── synthetic_pool/                # Random pools and analytical Hamiltonians
├── scripts/                           # Domain CLIs and cluster operations
├── tests/                             # CPU unit and integration tests
└── results/                           # Compact experimental receipts
    ├── alignment_dynamics/
    ├── capacity_scaling/
    │   ├── cath_pfam_benchmark/       # Seeded receipts and per-study manifests
    │   ├── mmseqs_natural/
    │   ├── synthetic_benchmark/
    │   └── manifests/                 # Cross-study fleet manifests
    ├── cpreq_invariance/
    ├── demand_measurement/
    └── supply_measurement/
```

## Documentation

- [docs/foundational-plm-theory.md](docs/foundational-plm-theory.md): Complete InfoSD mathematical formulation, dynamic loss transitions, and empirical reference constants.
- [docs/downstream-plm-design.md](docs/downstream-plm-design.md): General InfoSD downstream mid-training specialization framework and multi-mutant enzyme optimization track.

## Clustered capacity benchmarks

The synthetic and MMseqs2 natural studies use $15\times15$ grids. CATH/Pfam remains at $9\times9$. Calibration uses three paired seeds with at least one million residues each. Smaller historical cells remain visible in gray. The synthetic study also retains its 18 completed cells at depths 1,024 and 2,048. The 11 MMseqs2 blind targets include whole-cluster draws, capped and pruned controls, and three sequence-random draws.

Each cohort fits a Hill surface using effective depth $n_{\mathrm{eff},m}=1+M_+^{1-\alpha}(n_m-1)$, where $M_+$ counts clusters with more than one sample. Calibration and blind ladders share the fitted transition width, capped at 0.25.

The joint fleet schedules dense synthetic and MMseqs2 models from small to large parameter counts, refining $[0.45P^*,2.2P^*]$ as knees resolve. At each size, blind targets lead, followed by singleton controls and calibration cells. Once all three seeds confirm saturation, eligible ladders can skip remaining rungs of 107M parameters and above. A queued Spot worker pauses new submissions. CATH/Pfam stays frozen while receipt syncing and summary updates continue for Figure 8.

The MMseqs2 pure-singleton control draws one sequence per cluster ($n=1$) in eight nested sets from $M=4{,}096$ to $524{,}288$. With $K_{\mathrm{cluster}}=0$, Figure 9c estimates $P^*_{\mathrm{global}}(M)$ directly from $L_F^{\mathrm{cal}}(P)$, independently of the calibration surface. The $M=131{,}072$ and $524{,}288$ controls always run the full ladder through 436.3M parameters.

Figures 7–9 show a $9\times9$ matrix of anchor curves. The slices and collapse plots include midpoint measurements, and the surface fits use all eligible cells. Run `python scripts/capacity_scaling/plot_scaling_grids.py --full-matrix` to export the synthetic and MMseqs2 diagnostic grids as PDF and PNG.

The synthetic pool has 384-residue chains in eight 48-site domains. Each domain holds two universal header anchors, eight rooted directed conditional stars of one root and four leaves, and six family signature sites. Its analytical demand and Bayes losses are exact and are sealed with the Gate 1 audit by `stage_clustered_benchmarks.py --truth-output`.

Staging runs through `scripts/capacity_scaling/stage_clustered_benchmarks.py` and `stage_mmseqs_natural_benchmark.py`, manifests through `build_scaling_manifest.py`, execution through `run_spot_queue.py` under `scripts/cluster_ops/manage_cuihu_spot_fleet.py`, and whole-curve surface fits through `analyze_capacity_scaling.py`.

## Verification

Run the CPU unit-test suite:

```bash
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="" /home/lzp/miniconda3/envs/ct/bin/python -m pytest tests/
```
