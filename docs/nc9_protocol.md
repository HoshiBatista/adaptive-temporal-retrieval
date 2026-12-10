# NC9 — five authorized research workstreams, 2026-12-10

Latest user explicitly authorized all five proposed follow-ups. No FC/test447 rerun.
No paid API, new large model or native valid-time labels assumed. Negative results kept.

## A. Matched-update CE intervention

Six fresh trajectories: full N1-inner0 fit1241 and the FIRST NC8 seed1729 subset400,
crossed with optimization/mining seeds1729/1730/1731. Subset fixed without selecting
the best NC8 result. Same base, E5/fast pools,409score queries/399groups and R3 config.
Checkpoint/evaluate each trajectory after126 and388optimizer steps. These correspond
to the observed small/full original two-epoch counts; unlike NC8, every trajectory
uses the SAME388step linear schedule and38warmup steps, and the low checkpoint is
an intermediate state of that schedule. Do not equate it with an original two-epoch fit.

Reuse original group batches/mining, repeated epochs until the exact step budget.
Record examples/unique queries actually consumed; nominal fit size is not exposure.
Record loss, optimizer updates, training seconds, hardware/checkpoint hashes. Preserve
training RNG around checkpoint scoring. FP32/eager/TF32off on one RTX5060Ti, no fallback.
Raw predictions/logits written before metrics; identical head100 alpha.25 fusion.

Twelve predeclared development contrasts: full-minus400 at both checkpoints for each
seed (6),388-minus126 at each fit size for each seed (6). Paired query-group bootstrap
2000draws, seed1729, Bonferroni across12 (99.5833%). Report all directions and harms.
Same queries/paired seeds: do not claim independent409×12sample or population over
training seeds. Fixed updates control one compute axis; token counts, data composition,
actual exposure and GPU seconds remain separately measured, not declared equal.

## B/C. Target stabilization and feature ablation

Use full-fit388step outcomes across three seeds as repeated expensive-arm targets;
all409queries excluded from all CE/E5 fits. Router subexperiment splits these399groups
by label-free SHA256(seed1729,group), first two thirds train, remainder score. This is
an additional development split, not a new independent final test.

Frozen Ridge alpha1, median imputation+indicators and standard scaling fit ONLY on
router training rows. Six policies: single-seed1729 vs mean-three-seed training gains,
each generic/no_temporal/full pre-deep features using existing feature allowlists.
generic excludes time and version features; no_temporal retains version proxies;
full also includes temporal proxies. No HPO or
test calibration. Route deep iff predicted gain>0 (quality objective, no budget claim).
Evaluate on score groups against all three expensive-arm realizations and their mean.
This mean denotes expected quality across three trained arms, not logit ensembling
or three inference calls. Report route rates/cost proxies explicitly.

Primary seven conditional contrasts: mean-vs-single at each feature set and
no_temporal-vs-generic/full-vs-no_temporal for each target (family7,99.2857%). Baselines fast,
always-deep and own-route-rate random expectation; report regression counts and
prediction MSE descriptively. Cached CE results are offline outcomes/labels ONLY,
never router inference features. Record per-query decisions before scoring them.

## D. Independent external evaluation

Prepare pinned TEMPO history/hsm/politics source manifest, attribution/rights notes,
bounded downloader and overlap/group audit. Query rows remain unopened until role and
audit-access protocol fixed. Their gold outcomes are not used to select methods.
Corpus files total about1.18GB compressed: obtain required large-download authorization
after presenting the concrete file/resource plan. No official unlicensed code execution.
Own deterministic evaluator must be checked against documented official metric semantics.

Final methods/model hashes/contrast family and access log must be frozen before final
inference; model selection uses Company development only. Dataset counts are not power
proof; report dependence, exclusions and uncertainty. Primary full-corpus evaluation;
gold-negative exclusion is a separate offline diagnostic. Zero-shot vs Company-tuned
encoder controls language/domain transfer. Do not claim this gate completed by metadata.

## E. Historical applicability and harm

Audit published candidate datasets for event/valid intervals and evidence judgments;
query dates/publication dates/QA answers alone are insufficient. Preserve unknown as
unknown. No new manually labeled primary data or silently fabricated passage qrels.
Assess existing per-query harm and score changes separately from temporal correctness.
If no suitable accessible labels are found, report the exact capability gap and retain
the benchmark as pending. Unit/stress tests must not be presented as benchmark evidence.

## Execution and stopping

Commit protocol/code/plans before GPU. Sequential six trajectories,12checkpoints;
estimated70–95min from NC8 rates, hard session cap120min. Stop on failure/drift;
preserve partials, no replacement seeds. Freeze source, driver/helper/config/plan.
Raw root `artifacts/nc9_matched_steps_v1`; small numeric exports only under
`experiments/results`. After all trajectories, automatic CPU analyses B/C and aggregate
A run with frozen settings. External inference is separate and not silently launched.
