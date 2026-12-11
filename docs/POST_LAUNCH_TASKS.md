# Post-launch tasks

Work that was identified and deliberately deferred, mostly on the flagship launch night of 10 December 2026. It is an inventory rather than a plan: no priorities, no owners, and no claim that any item is still open when you read it. Check each against the tree before acting on it.

Until this file existed, items like these were filed verbally against "the post-launch list", which was a phrase in one section of [flagship-launch-decision.md](flagship-launch-decision.md) and not a document. Add to this file instead.

## Portability

- Two library modules hardcode one machine's checkout: `src/infosd/synthetic_pool/dataset.py:54` and `src/infosd/architectures/evaluation.py:593` both resolve `/Data/lzp/plm-capability-boundaries/output/canonical/s1_0_frozen_pools`. The package therefore runs only on this hub, and nothing reports that until someone tries it elsewhere; the remedy is configuration or an environment variable that fails explicitly when unset, never a second hardcoded path.
- `src/infosd/supply_demand/generation_eval.py:1165` appends the primary checkout's DIAMOND path as a search candidate. Same defect in a milder form: it works here, silently, and makes a missing binary look like a working one on the machine where it is absent.
- Two tests read untracked data under the primary checkout by absolute path: `tests/demand_phase_diagram/test_generation_and_memory_trap_eval.py:441` and `tests/demand_phase_diagram/test_vocab_natural_iso_ptotal.py:206`. They pass only on this host, and from a git worktree they reach outside the tree under test, so neither a branch nor a freeze governs what they read.

## Tests that depend on mutable state

- `tests/demand_phase_diagram/test_summarizer_common_support_and_calibration.py:372` reads the current contents of a sealed summary on shared storage on every run. A suite result therefore depends on a file that another process can rewrite, and a failure there is more likely to mean the file changed than that the code broke. Expected digests at the time of writing: `691665c7…` for the compact summary and `dc5bcb6a…` for the full one.
- Gitignored resources inside the repository root are absent from a fresh git worktree, because they are resolved relative to the running tree (`CODE_ROOT = Path(__file__).resolve().parents[3]`). On launch night this produced thirteen failures that read as code regressions; all of them were the missing `external/tools/diamond/diamond`. Anyone gating a merge in a worktree has to copy or link `external/` in first, and it would be better for the suite to say so than for each person to rediscover it.

## Flagship run

- Make the boot's checkpoint upload concurrent, so observability does not stop while a save is in flight. During a save the uploader works through checkpoints before it reaches logs, milestone records and milestone evaluation requests, which makes telemetry freshness meaningless for several minutes of every interval and was nearly misdiagnosed as a stalled trainer. The reasoning is in [flagship-launch-decision.md](flagship-launch-decision.md).
- Shard optimizer state across ranks to afford the larger capacity point, starting with a routing check on two CPU ranks. The `use_muon` flag lives on the parameter group, so a sharded wrapper that regroups parameters can silently give a trunk weight AdamW instead of Muon — a wrong update rule rather than an exception, which is why the check comes before the save-path consolidation work.

## Cleanups

These are unused symbols and duplicated helper functions inside otherwise distinct files, so no file-level scan finds them. A same-basename and identical-content scan over `src/` and `scripts/` returns only per-package module names (`model.py`, `training.py`, `evaluation.py`) and empty `__init__.py` files; that is the wrong shape and it reads as a clean tree.

- Collapse the duplicated helpers to one definition each. Counted over `src/` on 11 December: `_now_utc` is defined in 10 modules, the file digest helper in 9 (`sha256_file` in 4 and `_sha256_file` in 5), `_safe_spearman` in 4, `seq_sha256` and `count_model_parameters` in 3 each, `_safe_float` in 2, while `_resolve_git_commit` is referenced across 11 files and `_round_opt` across 6, including the rotary-embedding helpers in the same condition. This is the group worth doing first: a timestamp or digest helper that exists in several copies is how two receipts come to disagree about the same quantity.
- Most of the unused symbols from the completed architecture search are already gone, so do not go looking for them. `SE3RectifiedFlowHead`, `_AdaLNZeroMLPBlock`, `_AdaLNZeroFlowFormerBlock`, `SE3FlowFormerHead`, `SE3FlashFlowHead`, `DiffQKNormSelfAttention`, `IterativePairBiasRefiner`, `GatedCrossHomologSummaryInjector`, `run_demand_phase_and_panmodal` and `quantify_production_criteria` each have zero occurrences in `src/`, `scripts/`, `tests/` and `configs/` as of 11 December. What remains from that list is `load_statistical_ladder_20261106_records`, in two files, and a corpus write alias this check could not identify by name.
- Results data: `results/` holds 2,564 JSON receipts, of which 173 have no digest sidecar, 2 sidecars have no receipt, and 27 groups are byte-identical duplicates. An earlier pass counted 165 missing sidecars, so that figure grows as runs land and should be re-counted rather than quoted. Duplicates may be removed and missing sidecars added; nothing already sealed is rewritten or recomputed, and no existing digest changes.
- Check every caller before removing anything here. That is a standing rule in this repository, and the pruned architecture candidates are exactly the sort of name a frozen configuration can still carry as a string.

## Conventions

- Sweep [ANALYSIS_CONVENTIONS.md](ANALYSIS_CONVENTIONS.md) in the opposite direction: for each rule written there, ask whether a standing violation remains elsewhere in the repository. Every rule in that document was written from a defect found in one module, and the rules were written faster than anyone checked whether the same defect existed in the others.
