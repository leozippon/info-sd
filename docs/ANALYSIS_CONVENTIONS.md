# Conventions for Analysis Modules

Rules for the analysis modules under `src/infosd/prospective_validation/` and the receipts they write, for any other module that measures a quantity and reports it, and, in one rule, for the builders whose labels those analyses count. They exist because an analysis receipt outlives the conversation that produced it, and is usually read by someone who was not there.

## A conclusion that forecloses a cheaper alternative goes in a named constant with a test

When an analysis concludes that some cheaper course is not available — that a quantity cannot be rescaled, that a figure is one-sided, that a comparison is not a test — put the reasoning in a module-level named constant, emit it in the receipt beside the numbers it governs, and write a test asserting its load-bearing clause.

The clause is the part a future reader has to get past in order to take the shortcut. Assert that clause specifically, not merely that some note is present, so that softening the argument breaks a test rather than passing review.

This is worth the trouble for a reason that is not obvious. Prose in a document does not travel with the data: six months on, the receipt is open in an editor and the document is not, and the person reading it wants the cheap fix because the expensive one costs a quarter. The constant is in the file they already have, and the test is the only thing still arguing with them.

Two worked examples, both in `prequential_demand_probe.py`:

`RELABELLING_IS_INVALID_NOTE` carries the clause **both coordinates**. The cheap fix it forecloses is correcting a contaminated family count by relabelling each calibration arm at its curated count. That looks like an error in the independent variable, and it is not: each arm's gain was measured on a model trained on a corpus that contained the contaminating sequences, so the ordinate is affected too and is not separable afterwards. The test asserts the phrase, because without it the note reads like a caveat rather than a refutation.

The probe's family-count effect carries `bound: "lower"`, and a test asserts the label. A single pass under-learns family structure, so the measured effect bounds the true one from below only. Labelled, the figure says the law overstates by at least that factor; unlabelled, the same number would be quoted as a two-sided estimate, which the measurement does not support in the other direction.

### Guard a limit, not a finding

A guard protects wording against drift. It does not protect a claim against being wrong, and on a false clause it makes the error harder to remove rather than easier to find.

This rule found its own limit within hours of being written. The probe's family-count effect was reported with a clause asserting that the measured tiers and the law's calibration arms shared one set of units, so that the comparison between them held whatever those units denoted, and a test asserted that clause so a later reader could not soften it. A composition measurement then showed the tiers were almost entirely metagenomic assembly groups while the arms were about half curated families, so the clause was false and the comparison was not a test of the law at all. The guard would have preserved the false clause faithfully.

So guard the clause that states a limit, not the clause that states a finding. A limit — this is a lower bound, this is not a test of the law, this cannot be corrected by relabelling — stays true as evidence accumulates, and guarding it prevents the failure that actually happens, which is someone quietly dropping an inconvenient qualification. A finding can be overturned, and guarding it entrenches it against the evidence that should overturn it. Of the guards in `prequential_demand_probe.py`, the two that survived contact with new evidence both state limits; the one that failed stated a finding.

When a guarded clause does turn out false, replace the constant and record the withdrawal inside it. Do not loosen the test until it passes: that leaves the module asserting a weakened version of something that should have been removed.

And treat the withdrawal as a search rather than a repair. What fails is the premise the claim rested on, and premises are shared, so before closing a withdrawal find every other result resting on the same one. Tonight's false clause was a population claim — which corpora the published demand law may be evaluated on — and a second result rested on it unnoticed for two hours after the first was withdrawn: the capacity-knee sweep's family-count test, whose corpora are the same identifier sets as the probe's tiers.

## Keep halves of a claim apart when they rest on different evidence

A conclusion whose negative and positive halves have different support should say so in its own fields, not merge into one assertion. Report what is measured as measured, and what is conjectured as null, with a field naming the measurement that would settle it.

`demand_axis` does this. That family count does not carry content is settled without any estimator. That data volume does carry content is a conjecture, because code length was measured at one data volume only, so `data_volume_carries_content` is null and `data_volume_decided_by` names the nested-corpora measurement that decides it. A reader who wants the stronger claim can see precisely what is missing.

## Fail on a missing or empty input, never on a reduced sample

An input directory that does not exist, is not a directory, or holds nothing matching must raise. Check it per directory, not over the aggregate: an analysis taking a repeatable `--dir` that only checks whether it found anything in total will silently analyse a subset when one path is mistyped, and report a result from whatever happened to be there. `_require_receipt_paths` in `demand_supply_matrix.py` is the shared helper.

The same applies to a decomposition that must account for a total. If the components an analysis knows how to classify do not sum to the figure they are meant to explain, raise rather than reporting a partial decomposition, which would be worse than reporting none.

## Keep censored observations, and say how many

A bootstrap draw that pins at a boundary of what an estimator can represent is censored, not missing: it carries direction even though it carries no value. Drop such draws and both percentiles move inward, which can manufacture an exclusion the draws do not support. Keep them at their boundary, take percentiles as order statistics so an end can be open, and report the pinned fraction at each end beside the interval. Only an observation that carries no information at all is dropped, and its count is reported too.

Report the range an estimator can represent beside every interval, and when a reference value lies outside that range, report coverage as null rather than false. An interval cannot be evidence about a value the estimator could never have returned; the pinned fraction at the near end is the quantity that bears on it.

## An identifier space not derived from a curated annotation is constructed as explicitly absent

When a builder has no curated annotation for a record, it records the absence. It must never mint a label out of whatever string is to hand — a record-id prefix, an accession prefix, the id itself — because later code cannot tell such a label from a real one, and anything that counts labels will count it as a family.

Two cases were found on 2026-12-10, each one a comment describing something the code did not implement.

On the sequence side the OMG_prot50 reader labelled every record `OMG:<prefix of its record id>`, up to 24 characters, which names the metagenome assembly or sample and not a protein family; the expanded pure-sequence corpus builder did the same, and mixed those labels into its seed beside Layer-1 families. That is 20,000 to 25,000 such "families" per 1.5 to 2.2 M OMG sequences, in groups of up to about 21,000. Family ids are 32-bit hashes of the label and the prefix space cannot be enumerated, so the labels cannot be separated afterwards: the whole of OMG and the whole of that seed are now read as family-less (`f045918`).

On the structure side the ingesters labelled any chain whose accession maps to no Layer-1 family `AF3D:<first four characters of the accession>`, which buckets together every `A0A0...` AFDB entry, every chain of one PDB entry and all ESM Atlas `MGYP...` entries. That is `91.5%` of Track A AFDB50 chains, about `100%` of Foldseek PDB100 chains and `98.5%` of CATH50 chains — roughly 100,000 pseudo-families in Track A alone. Four characters can be enumerated, so these ids are now read as absent at load time (`27e05c1`). Older writers also labelled some chains `STRUCT3D:<full id>`; those are per-chain singletons, cannot be enumerated, and stay as a recorded residue.

Two consequences belong with the rule. Any family count taken from such ids counted sample or accession buckets as protein families, which includes every structure family count reported before 2026-12-10, so the sealed index computes no structure family count and records each source's family-id semantics instead (`NON_LAYER1_FAMILY_IDS` and `STRUCT3D_PSEUDO_FAMILY_IDS` in `src/infosd/panmodal_arena/dual_track_index.py`). And an analysis that counts labels inherits the defect in silence: the published demand law's independent variable is a family count of exactly this kind, which is why that axis was retired rather than refitted.

## Print the distance to each candidate, not only which one is nearer

A reading that compares candidate explanations must report how far the measurement lies from each of them. "Nearer passes at 8 of 8 readouts" alongside a passes prediction that overshoots by 60% tells a reader the opposite of what the numbers say, and the same omission turns a family-count offset of 0.0022 bits/res into a result when the two seeds at that capacity differ by 0.0023.

The rule is one line of output and it costs nothing: beside the verdict, the value and its distance to every candidate, and beside a difference, the spread of the runs it was taken over. Three readings in this sweep needed it, which is why it is here rather than in one module.

A comparative verdict is also not a measurement. Where a reading says which candidate is nearer, it should say plainly when the measurement is outside all of them, because that is the case where the question as posed has no answer and continuing to report a winner is misleading.

## Measure a quantity in the condition you will use it in

A number carries the conditions it was measured under. Quote it in different conditions and it becomes an assertion about them, usually a wrong one, and nothing in the number says so. Before a measurement is used as a threshold, a floor, a yardstick or a slope, state the regime it spans and the regime it will be applied in, and if they differ, say so or measure again.

This is the failure that recurs most, and it recurs because every instance looks like diligence. The measurement is real, the arithmetic is right, and the standard error is small.

Four instances from one night, all on the flagship's launch. A capacity comparison between model sizes was fitted over a window of realized tokens that lay entirely inside the learning-rate warmup, where every size follows the same schedule by construction: the fit returned the sizes indistinguishable, with convincing standard errors, and the null had been imposed by the window rather than found in the data — restricted to the constant-rate plateau the same quantity separated monotonically at seven standard errors. The noise scale that comparison was judged against came from a replicate with two readouts taken at a quarter of the final learning rate, and was applied to differences measured at six to twelve times the tokens and at the full rate. A step-time alert threshold was set from tens of steps and would have fired four times an hour for a fourteen-day run, because the question it keyed on — how large do excursions get — is the one a short sample cannot answer. And a calibration floor measured below a capacity knee was quoted as the healthy range for runs whose position relative to that knee was the open question.

The remedy that transfers is not a wider margin. It is to key the quantity on something the measuring condition cannot distort: a sustained shift in a median rather than a single excursion, a slope fitted where the schedule is constant rather than across a ramp, a scatter taken along the trajectory being compared rather than from a different one. When the right condition is unavailable, report the quantity with its condition attached and the limitation stated, rather than the quantity alone. An unmeasured noise scale, named as unmeasured, is more useful than a measured one from the wrong regime, because the first invites the measurement and the second forecloses it.

A second corollary, from the same night and the same shape. When two estimators of one quantity disagree, which is the conservative one is a fact about the sample and not a property of the estimators. Residual scatter about a fitted line and second differences of the same series bracket a noise level from opposite sides and converge as observations accumulate, so their ordering flips: at four observations one was larger, at six the other. Naming one of them conservative once and quoting it thereafter put a figure into a report that was the optimistic one by then. Report both, and identify the conservative figure from the data each time — which costs a line and removes the assumption entirely.

A corollary worth stating separately, because it is easy to miss while doing everything else right: an artifact that tests a fix must have been built after the fix. Verifying against whatever artifact happens to be running is attractive precisely because it is already there, and it predates the change.

A calibration is the sharpest case, because it exists to be carried somewhere else. A bias curve measured on a control licenses a correction only inside the conditions it was measured in, and for the demand estimators those conditions turned out to have five axes that nobody listed in advance. One evening's work on demand by family count and depth met all five: across corpora (a family-count exponent fitted on metagenome assembly buckets, read as one over homologous families), across estimators (a depth-only bias measured on block ladders, nearly cited for a single-pass online run), across depth ranges (the asymptotic `(k/2) log n` parameter count read at 16 to 256 sequences per family, where the exact code implies 5.8 to 10 of the 19 parameters per position), across optimisation budgets (a planted calibration at 8 to 128 optimizer steps for curated cells of 256 to 4,096 at the same depth), and across hardware (a calibration on one cluster's accelerators for a ladder whose corpus is built on another's). The first was found in an exponent already published; the other four were caught before any corrected number existed. Before a curve corrects anything, list where it was measured and where it will be applied on every axis the estimator can feel, including the ones that look like infrastructure.

Where it is possible, the better remedy is to remove the axis rather than measure the transfer. A confound held equal by construction needs no licence. Reading family depth along constant products of depth and family count gives every cell the same optimizer budget and warm-up. A planted mirror built at the application's own depths, family counts and batch matches the calibration to its use. Running calibration and measurement on one cluster, with the corpus built where its labels live and copied to where it runs, holds the hardware equal instead of testing it. A measured correction carries its own error and its own range of validity, and the transfers above were all corrections about to be carried outside that range. Record an axis removed this way as held equal by construction, not measured, together with the reason.

## A caveat that does not change what you do is decoration

If a caveat invalidates an inference, it must block the inference, not travel beside it. A qualification placed next to a conclusion it undermines is worse than an unqualified error, because the qualification makes the conclusion look handled — a reader sees the caveat, assumes it was taken into account, and inherits the conclusion anyway. The test is behavioural: if writing the caveat down changes nothing about what gets claimed, it is decoration.

Two instances from one night, and the second shows how far such a conclusion travels. A capacity gap was extrapolated eighteenfold from three slopes fitted over *nested* windows, and the extrapolation was published together with the observation that nested cumulative fits on a decelerating curve produce a mechanically declining slope whether or not anything is converging. That observation does not qualify the extrapolation; it removes its basis, because three nested fits cannot distinguish decay from the artifact. Refitting over two disjoint equal-width windows then found the gap flat — `0.0273` against `0.0268`, `0.06` sigma from no change — and the extrapolation was retracted. By then the trend had already been relayed onward by a reader who had been told the fits were nested and had reasonably assumed it was accounted for.

The repair is mechanical. When a caveat occurs to you, ask what claim would have to be withdrawn if it were true, and withdraw it before writing either down. Then look for the measurement the caveat implies — here, disjoint windows instead of nested ones — because a caveat that blocks an inference usually names the experiment that would settle it, and that experiment took twenty minutes against a fourteen-day run.

## Two observations that share a failure path are one observation

Before treating two findings as corroborating, check whether a single cause would produce both. If it would, they are one finding with two names, and reporting them together overstates the evidence by exactly the amount that matters.

Two forms of this appeared in one night. A milestone evaluation's request file was missing, and so was the log the evaluation would have written; the second absence was read as confirming the first, when both files lay under the same directory whose writes were blocked — so the second observation carried no information the first had not already given. And a capacity conclusion was supported by a loss and by a reusable gain measured at the same checkpoints, which look like two instruments until one notices the identity relating them: `delta_h_shared_cal + delta_h_family == log2(20) - L_H_cal`, so the two differ only by the calibration error and agreeing was arithmetic rather than evidence.

Where an identity relates two reported quantities, state it where they are reported, and report one of them. Where two observations share a path that could fail, say which path, and look for a third that does not use it.

## Test what you already wrote before overturning it

When a number you have previously explained starts to look wrong, re-run the explanation that is on record before reporting the number as unexplained. The recorded explanation is cheap to test and it is the only hypothesis already known to have fitted.

This cost the most of anything in the launch analysis. Three marginal-gain figures, `0.0414`, `0.0387` and `0.0406` bits/res per doubling, were reported as wrong at the time with no identifiable mechanism, supported by an argument that they were arithmetically impossible: the base run's reusable gain had moved `0.4368` to `0.7198` over `2.58` doublings, an average of `0.1097`, so a third of that could not be a slope. The argument was valid about the plateau and silent about the ramp. The launch record already said, in a line written hours earlier, that those figures came from a fit at learning-rate multipliers of `0.37` to `0.62` over `0.886` to `1.476` G tokens — and a plain least-squares fit of the reusable sum over exactly those three readouts returns `0.0418`, `0.0396` and `0.0416`, matching all three within `0.001`. A reproduction that took one command undid a retraction that had already been relayed onward and had already produced an instruction to delete the figure from every document.

The coordinator's half of the rule is the more useful one, because it does not depend on the person holding the wrong belief noticing: when a sub-agent reports that a previously explained number is now unexplained, the first instruction back is to test the recorded explanation. A claim of impossibility is a claim about a regime, so the answer is always to ask which regime the number was measured in.

## An instrument that cannot tell silence from absence is not an instrument

Before trusting a watcher, ask what it reports when the thing it watches is present but invisible to it. If the answer is the same as when the thing is genuinely gone, the watcher cannot support a decision, and it will be believed anyway because it answers in the same confident form either way.

Three of these appeared in one night, in three different instruments, and each had a second differently-sourced number available that contradicted it. A test suite's log tail stopped advancing and was read as a stall, when `pytest` block-buffers its stdout under redirection — a healthy run was killed at 51 per cent on that reading. `free -g` was read as the available memory of an 8 GiB container, when it reports the 503 GB of the host; the figure was correct and the frame was wrong, which is the same defect as reading a ramp-window fit as a plateau measurement. And a queue status was read as showing a training job had exited, when its active-task list is capped at twenty entries and another agent's jobs had filled it; the GPU quota still counted the job's 32 cards, which is the only reason the false reading was caught.

So test a signal that cannot be truncated, buffered or scoped away: a monotone counter, a quota number, a digest a consumer writes when it has acted. Print the raw reading beside the verdict, so that a contradiction between the two is visible to whoever reads the report rather than resolved silently in favour of the verdict.

## A check whose evidence has no legitimate source invites a forged one

A gate that demands a receipt is only as good as the receipt's provenance. If nothing in the repository can produce the artifact a check requires, the check will be satisfied at the worst possible moment by someone writing the artifact by hand — and it will pass, because a hand-written receipt is indistinguishable from a measured one once it is on disk. This happened here in the small: a bring-up gate refused to create the capacity ladder without a receipt showing that memory sharding reproduced the replicated path, and no script produced that receipt. The remedy is to write the producer before or with the consumer, to have it read instruments rather than arguments — the trainer's own step logs, not a number passed on the command line — and to seal what it writes, so that the only cheap way to satisfy the gate is to run the test.

The same reasoning applies to a tolerance. A threshold the evidence cannot be judged against is a number chosen to be passed. Require the receipt to carry the floor the measurement is bounded by, measured the same way as the quantity it bounds, and let the gate compare the two rather than compare one against a constant.


## Commit explicit paths, never the index

In a shared working tree another agent can stage files between your read of the index and your commit, so `git add` followed by `git commit` lands whatever the index happens to hold at the moment it runs. Commit the paths you chose: `git commit -- <paths>`. Reading the staged diff first is weaker protection rather than an equivalent one, and it fails in the same shape as the defects above — something true when it was checked and false when it was relied on.

Tonight that cost one commit its label. A documentation commit swept in nine files of another agent's finished work, 286 lines that had been unstaged when the tree was last read. The content was intact and the remedy was to record the provenance rather than to repair the commit: a revert would have destroyed finished work to correct a message, and an amend would have rewritten history that several agents were working from.
