# Conventions for Analysis Modules

Rules for the analysis modules under `src/infosd/prospective_validation/` and the receipts they write. They exist because an analysis receipt outlives the conversation that produced it, and is usually read by someone who was not there.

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

## Keep halves of a claim apart when they rest on different evidence

A conclusion whose negative and positive halves have different support should say so in its own fields, not merge into one assertion. Report what is measured as measured, and what is conjectured as null, with a field naming the measurement that would settle it.

`demand_axis` does this. That family count does not carry content is settled without any estimator. That data volume does carry content is a conjecture, because code length was measured at one data volume only, so `data_volume_carries_content` is null and `data_volume_decided_by` names the nested-corpora measurement that decides it. A reader who wants the stronger claim can see precisely what is missing.

## Fail on a missing or empty input, never on a reduced sample

An input directory that does not exist, is not a directory, or holds nothing matching must raise. Check it per directory, not over the aggregate: an analysis taking a repeatable `--dir` that only checks whether it found anything in total will silently analyse a subset when one path is mistyped, and report a result from whatever happened to be there. `_require_receipt_paths` in `demand_supply_matrix.py` is the shared helper.

The same applies to a decomposition that must account for a total. If the components an analysis knows how to classify do not sum to the figure they are meant to explain, raise rather than reporting a partial decomposition, which would be worse than reporting none.

## Keep censored observations, and say how many

A bootstrap draw that pins at a boundary of what an estimator can represent is censored, not missing: it carries direction even though it carries no value. Drop such draws and both percentiles move inward, which can manufacture an exclusion the draws do not support. Keep them at their boundary, take percentiles as order statistics so an end can be open, and report the pinned fraction at each end beside the interval. Only an observation that carries no information at all is dropped, and its count is reported too.

Report the range an estimator can represent beside every interval, and when a reference value lies outside that range, report coverage as null rather than false. An interval cannot be evidence about a value the estimator could never have returned; the pinned fraction at the near end is the quantity that bears on it.
