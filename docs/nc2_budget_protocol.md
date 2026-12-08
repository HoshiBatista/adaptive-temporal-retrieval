# NC2-P — learned prefix budgets, development protocol

Frozen before new comparisons. Reuse historically observed N1 train partitions:
inner OOF1650 for targets/fitting/calibration, outer408 for development evaluation.
Outer queries/groups are excluded from all inner base fits and router fitting;
outer outcomes have historical exposure. This is not a fresh confirmatory test.
Company validation/test447 and transfer outcomes are prohibited in this experiment.

1. Verify N1 plan, committed summary hashes, prediction/outcome/checkpoint hashes,
   exact partition coverage and K100 rank/metric parity. Use NC1 prefix fusion,
   alpha.25 and K=[0,10,25,50,100]; recompute normalization within each prefix.
2. Train four independent Ridge(alpha=1) gain regressions relative to K0 on inner
   OOF targets, with median imputation/missing indicators and standard scaling.
   K0 predicted gain is zero. No hyperparameter search or outer-label calibration.
3. Three feature sets: full; no_temporal (existing exclusion list); generic
   (also excludes all VERSION_FEATURES). Only whitelisted pre-deep features allowed.
   Lexical date/duplicate signals are proxies, not established valid-time ability.
4. Choose argmax(predicted_gain - lambda*K), ties favor smaller K. For caps25/50,
   lambda>=0 is the smallest binary-searched nonnegative penalty meeting inner
   mean pairs<=cap (80 steps; if lambda0 is feasible retain0). Freeze that scalar
   for outer inference. Report realized outer cost and budget drift, even overspend.
5. Separate fit and evaluate commands. Persist JSON models and outer decisions from
   predeep features BEFORE opening outer predictions/outcomes. Evaluation must verify
   predeep features equal the corresponding frozen prediction features. Raw models,
   per-query assignments and metadata stay ignored; export aggregate hashes publicly.
6. Controls: all five fixed K; uniform random-K expectation; seeded permutation of
   each policy's K assignments; exact expected quality over all permutations of its
   K histogram. The last two preserve realized pair cost exactly. Fixed25/50 comparisons
   are descriptive when realized costs differ; do not claim matched wall-clock cost.
7. Two primary development contrasts: full minus histogram-shuffle expectation at
   cap25 and cap50. Paired query-group bootstrap2000, seed1729, Bonferroni97.5% intervals
   across these two contrasts. Other policies/ablations are descriptive95% intervals.
   Conditional on fixed base fits and observed histogram; not end-to-end uncertainty.
8. Record nDCG10, Recall10/100, K histogram, pairs/query and input/source hashes.
   No gold oracle as deployable policy, no selecting the best outer result, no novelty
   or latency claims. Real selective-K GPU scoring/timing is a separate next study.

Run with the existing environment:
```
uv run python -m temporalproof.evaluation.budget_policy --phase fit
uv run python -m temporalproof.evaluation.budget_policy --phase evaluate
```
