# InfoSD: An Information Supply-Demand Theory of Protein Language Models

This repository contains the theory specifications, `InfoSD-Bench` evaluation suite, controlled pretraining pipelines, prospective validation experiments, and experimental receipts accompanying the manuscript *An information supply-demand theory of protein language models*.

## Overview

Evolutionary reuse separates the predictive value of a protein constraint from the capacity required to represent it: a single constraint recurring across thousands of proteins can improve millions of predictions once learnt. Information Supply-Demand Theory (InfoSD) relates the information required to represent these reusable constraints to the effective capacity a model acquires during training and accesses at inference. It predicts when additional capacity favours transfer to unfamiliar folds, when gains concentrate within familiar families or individual sequences, and how small-scale measurements can guide model sizing before full-scale pretraining.

## Theory and Canonical Notation

For a training corpus of $N$ sequences spanning $M$ structural superfamilies ($D$ total residues), lossless description demand $K = K_{\mathrm{reuse}} + K_{\mathrm{individual}}$ balances against model information supply $\mathcal{S}(t) = c(t)\,P + B_{\mathrm{ext}}$ in global bits:

$$
\mathcal{S}(t) = c(t)\,P + B_{\mathrm{ext}} \;\longleftrightarrow\; \underbrace{K_{\mathrm{shared}} + K_{\mathrm{family}}}_{K_{\mathrm{reuse}}} + K_{\mathrm{individual}} = K, \qquad K_{\mathrm{family}}(M) = A M^{\alpha}
$$

- **Information demand (`bits`)**: cross-fold physical grammar $K_{\mathrm{shared}} = O(1)$, sublinear family-specific evolutionary constraints $K_{\mathrm{family}} = A M^{\alpha}$ ($0 < \alpha < 1$), reusable demand $K_{\mathrm{reuse}} = K_{\mathrm{shared}} + K_{\mathrm{family}}$, and non-transferable sequence idiosyncrasies $K_{\mathrm{individual}} = O(N)$. Accumulated corpus prediction savings are $B_{\mathrm{corpus}} = D \cdot \Delta h$.
- **Information supply (`bits` and `bits/param`)**: finite-horizon effective storage efficiency $c(t)$ (with random-sequence asymptotic ceiling $c_{\infty}$), parameter count $P$ (matched to calibration), external evidence supplied at inference $B_{\mathrm{ext}}$, and controlled generalisation window $W = E_{\mathrm{mem}} / E_{\mathrm{gen}}$.
- **InfoSD-Bench three-tier gain decomposition (`bits/res`)**: across training chains ($L_T$), unseen homologues ($L_H$), and held-out folds ($L_F$) relative to the uniform amino-acid entropy $H_0 = \log_2 20 \approx 4.32193$:

$$
\log_2 20 - L_T = \underbrace{(\log_2 20 - L_F)}_{\Delta h_{\mathrm{shared}}} + \underbrace{(L_F - L_H)}_{\Delta h_{\mathrm{family}}} + \underbrace{(L_H - L_T)}_{\Delta h_{\mathrm{individual}}}, \qquad L_F = L_F^{\mathrm{cal}} + \Delta_{\mathrm{cal}}
$$

- **Prospective sizing and calibration guardrail**: supply-demand ratio $\eta(t) = c(t)\,P / [K_{\mathrm{reuse}} - B_{\mathrm{ext}}]_+$, prospective capacity prediction $P^*(M, t) \simeq [K_{\mathrm{shared}} + A M^{\alpha} - B_{\mathrm{ext}}]_+ / c(t)$, and calibration penalty guardrail $\Delta_{\mathrm{cal}}(t) \le \Delta_{\mathrm{cal}}^* = 0.25\;\mathrm{bits/res}$.

## Key Empirical Results

- **Open-model audit (`76` protein models and `15` text controls)**: On UniRef50 (`60.31M` clusters, `17.28B` residues), cumulative prediction savings saturate near `27–29 Gbit` (`1,425` to `1.79 bits/param` across ESM-2 8M–15B). Distant-fold gain $\Delta h_{\mathrm{shared}}^{\mathrm{cal}}$ plateaus beyond 650M while family-specific gain $\Delta h_{\mathrm{family}}$ continues to grow, and native sequence likelihoods rarely improve beyond explicit evolutionary controls (Profile, Potts, GEMME) across `201` ProteinGym assays.
- **Memorisation tracks transfer decline**: Aligning training trajectories by individual-sequence advantage $\Delta h_{\mathrm{individual}}$ explains `94.8%` of calibrated unseen-fold gain variance across autoregressive scales (`R² = 0.974–0.985` on synthetic pools). Crossing $\Delta_{\mathrm{cal}} > 0.25\;\mathrm{bits/res}$ coincides with `40–53%` final-layer burial geometry loss and high-identity (`>=90%`) generative copying.
- **Training objectives set the generalisation window and can reverse scaling**: Random-sequence ceilings $c_{\infty}$ (`2.98` AR, `0.70` MLM-15%, `0.47` MLM-30%, `0.27` MLM-50%/MDM bits/param) produce a nearly `22`-fold spread in the controlled generalisation window $W$ (`6.3` AR, `23.5` MLM-15%, `137.7` MDM). Consequently, a `4x` MoE capacity increase improves ProteinGym mutation ranking under MLM-15% (`0.1207 -> 0.1402`) while impairing it under AR (`0.0896 -> 0.0618`, $\Delta_{\mathrm{cal}}$ `0.233 -> 8.070`).
- **Readout, candidate selection, and structural information**: Linear probes on frozen representations recover abundance and stability signals overlooked by native likelihoods (`14/62` models). In low-identity generation (`<20%`), models' own likelihoods achieve `-14.1%` of oracle TM-score gain over random selection, whereas target-family Potts scoring recovers `+22.5%`. Continuous 3D coordinate reading recovers `+0.328 bits/res` over discrete structure tokens.
- **Prospective sizing of a `2.93B` model**: Extrapolating sublinear family demand ($K_{\mathrm{shared}} = 28.53\;\mathrm{Mbit}$, $\alpha = 0.775$) from `500–2,000` families to `57,285` effective families (`1.05B` zero-leakage residues) guided a `2.93B`-parameter (`978M`-core) model. Across `14` epochs (`14.68B` tokens), unseen-fold gain $\Delta h_{\mathrm{shared}}^{\mathrm{cal}}$ improved monotonically at all checkpoints (`0.3222 -> 0.4463`, $\Delta_{\mathrm{cal}} = 9.8\times 10^{-5}$, `0` training-match generations), outperforming four matched `14`-epoch empirical scaling-law controls (`155M` and `420M` AR, `182M` MLM, and `1.74B` iso-FLOP MLM).

## Repository Structure

```text
├── configs/scaling_controls/          # Same-corpus empirical scaling-law control specifications
├── docs/                              # Theory specification, epistasis design, summary, logbook, and registry
├── src/infosd/                        # Core InfoSD Python package
│   ├── core/                          # Canonical notation mapper, atomic I/O, DDP gather, provenance, geometry
│   ├── synthetic_pool/                # Pure-random, analytical Hamiltonian, and heterogeneous synthetic pools
│   ├── memory_capacity/               # Pure-random c(t), c_infty, and E_mem / W calibration
│   ├── architectures/                 # Looped, Block/Full AttnRes, mHC, MoE, and Engram mechanisms
│   ├── supply_demand/                 # Three-tier holdout decomposition, T* calibration, sizing, AF3 audits, watchdog
│   ├── multimodal/                    # Continuous SE(3) reading, structure dropout, geometry heads, track bits
│   ├── multimodal_design/             # Multimodal conditioning and inverse-folding design utilities
│   ├── probing/                       # Layerwise linear probes (stability, burial, long-range contacts)
│   ├── evolutionary_benchmark/        # Zero-leakage Profile, Potts, and GEMME baselines
│   ├── open_model_audit/              # Open-PLM UniRef50 bit-absorption audit and open-SOTA 3-track adapters
│   ├── pure_sequence_flagship/        # 2.93B InfoSD-guided flagship sizing, pretraining, and scaling-law controls
│   ├── panmodal_arena/                # Pan-modal MoE+AttnRes+SE(3) arena, megacorpus streamer, dual-track flagship
│   ├── prospective_validation/        # Blind M x P demand-supply matrices, 3D interventions, and adjacent controls
│   └── epistasis_specialization/      # Low-mask (0, 15%] epistasis mid-training and wet-lab enzyme optimization
├── scripts/                           # Domain-organized training, evaluation, streaming, and summary CLIs
├── tests/                             # CPU unit and integration test suites
└── results/                           # Compact experimental JSON/CSV receipts organized by scientific study
```

## Documentation

- [docs/foundational-plm-theory.md](docs/foundational-plm-theory.md): Complete InfoSD mathematical formulation, dynamic loss transitions, and empirical reference constants.
- [docs/downstream-plm-design.md](docs/downstream-plm-design.md): General InfoSD downstream mid-training specialization framework and multi-mutant enzyme optimization track.
- `docs/summary.md` (kept locally, not tracked in git): Concise architectural overview and milestone ledger.

## Verification

Run the CPU unit-test suite:

```bash
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="" /home/lzp/miniconda3/envs/ct/bin/python -m pytest tests/
```
