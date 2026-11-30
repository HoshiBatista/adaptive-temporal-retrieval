# M4.18 — Availability-only temporal feature ablation

The availability-only learner scored grouped OOF nDCG@10 **0.198127**.
The full temporal learner scored **0.199088**, the non-temporal learner
**0.196417**, and original hybrid **0.197016**. Both incremental contrasts
have intervals containing zero.

## Intervention specified before fitting

The ablated model retains the four M4.13 lexical/retrieval features and
only the indicator that both query and document policy days are available.
Its feature vector has five columns. The exact-match column is physically
excluded from scaler fitting, model fitting and held-query inference.
Known equal and known unequal days therefore supply the same temporal value.

Preserve the frozen date parsers, M4.6 document representatives, rank-stratified
weak sampler, query eligibility, StandardScaler and balanced logistic C1.
Five query-group folds remain fixed. Scalers and models fit only fitting
groups, and predictions cover all500 training queries.

Both ablation runs have byte-identical plans, model states, per-query
metrics and summaries. The repeated full control reproduces the prior
per-query checksum. Non-temporal control metrics are checksum-pinned.
Fit-query sets, held groups, pair counts and published-positive counts
match between ablated and full temporal arms.

## Results

| Metric | Non-temporal learner | Availability only | Full temporal |
| --- | ---: | ---: | ---: |
| nDCG@10 | 0.196417 | 0.198127 | 0.199088 |
| Recall@10 | 0.250133 | 0.252800 | 0.254300 |
| Recall@20 | 0.302767 | 0.305100 | 0.304767 |
| Recall@100 | 0.426433 | 0.426433 | 0.426433 |

Availability minus non-temporal nDCG is **+0.001710**, paired group95%
interval **[−0.000190, +0.003905]**. Full temporal minus availability
is **+0.000961**, interval **[−0.000553, +0.002552]**. The ablated model
minus hybrid is **+0.001111**, interval **[−0.003292, +0.005435]**,
so its promotion gate fails. No independent advantage of either marginal
addition is established by these comparisons.

All five availability coefficients are positive after scaling, approximately
+0.09 to +0.15. This is a model diagnostic conditional on the selected
training pairs. Each contrast refits the complete model, including the
original four coefficients. The observed means do not isolate independent
causal effects of date availability or equality.

Comparable-day coverage remains596 pairs on37 queries. The raw extraction
still identifies187 matches for auditing, but the ablated model never receives
their equality values. The date features remain limited to M4.6's training
representatives. This scope creates availability differences that need
investigation before a generalization evaluation. The repeatedly examined
train500 selection and incomplete judgments remain additional limitations.

## Verification

All305 source-enabled tests passed. New tests verify that the selected
availability column cannot depend on match values, that known nonmatches
remain available and that invalid column shapes fail. Ruff and diff checks
pass. Full fitted models and per-query rows remain in ignored local output.
The new jobs ran on CPU using existing GPU retrieval results.

Local MLflow run `0a36be9965824cd088c695dbd252cfef` contains the metadata
aggregate and scalar metrics.
[Aggregate](../experiments/results/m4_pair_availability_train500_v1.json)

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.pair_logistic --sampler stratified --temporal --availability-only --output artifacts/m4/pair_availability_train500_v1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.pair_logistic --sampler stratified --temporal --availability-only --output artifacts/m4/pair_availability_train500_replay_v1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.pair_logistic --sampler stratified --temporal --output artifacts/m4/pair_availability_actual_control_v1
TEMPORALPROOF_REFERENCE_TESTS=1 uv run --frozen --extra tracking --extra dense --extra routing pytest -q
```

Use fresh output paths. Next compare the restricted document scope with
applying the same frozen extractor to the shared unlabeled corpus, while
keeping train queries, labels, folds and model settings fixed. Report
changes in availability before scoring.
