# M4.11–M4.12 — Pair sampling and grouped lexical-reranker feasibility

The training audit found **74 unjudged candidate occurrences with the same
normalized text as a published positive for that query**. A naive top-four
negative sampler would include 23 such examples. The cleaned sampler removes
own-positive aliases and repeated text, leaving four weak examples per query.

A first grouped logistic reranker trained on the cleaned examples scored
**nDCG@10 0.006309**, against hybrid **0.197016**. The paired delta
**−0.190707**, group95% interval **[−0.217659, −0.163841]**, is strongly negative.
This baseline stays out of validation and is retained as a failed training
recipe. Hybrid remains the reference.

## M4.11 pair audit

The full training split has 5,139 published positive query/document pairs.
The frozen train500 selection has 1,248 positives, of which 507 occur inside
its hybrid top100 pools. The remaining 49,493 candidate occurrences lack a
positive judgment. Positive-text aliases occur on 50 queries.

Two deterministic samplers were compared without fitting a model. The raw
sampler takes the first four unjudged candidate IDs. The cleaned sampler
also excludes normalized text matching this query's positives and repeated
negative text. It retains 2,000 weak pairs across 500 queries. The retained
examples still have unknown relevance. They are weak training examples,
not verified negative judgments.

Five GroupKFold partitions use the frozen query groups and seed1729.
Training-pair construction consults each fitting query's own labels.
The shared corpus remains available as in previous retrieval experiments.
Exact-query grouping does not establish complete semantic decontamination.

## M4.12 learned feasibility baseline

A fixed StandardScaler and balanced LogisticRegression, C1, max_iter2000,
is fitted within each of the five query-group training folds. The scaler
also fits only that fold. Features are word-set Jaccard, normalized
character-trigram Jaccard, inverse original rank and original RRF score.
Predictions for a held query use its text, passage text and fast retrieval
signals. Query IDs and judgments are excluded from inference features.

Only positives inside a fitting query's top100 are used for this experiment.
Queries without a retrieved positive are excluded from fitting but retained
in held-out scoring. Each eligible fitting query supplies up to four cleaned
weak examples. Fold fit-pair counts are 1,322, 1,359, 1,343, 1,349 and 1,279.
The held-out predictions cover all500 queries. Original qrels and all candidate
IDs stay intact. There is no operating-point search.

| Metric | Hybrid | Grouped OOF logistic |
| --- | ---: | ---: |
| nDCG@10 | 0.197016 | 0.006309 |
| Recall@10 | 0.251133 | 0.010733 |
| Recall@20 | 0.306767 | 0.026233 |
| Recall@100 | 0.426433 | 0.426433 |

Every fold assigns a negative coefficient to the RRF score after scaling,
ranging from about −0.70 to −0.86. This is consistent with rank-biased
negative sampling: the recipe preferentially samples high-ranked unjudged
candidates. It can reward low-score candidates in deployment. These
coefficients identify a plausible failure mechanism, while a separate
sampling intervention is needed to test causality.

This experiment evaluates the particular feature set and sampling recipe.
It does not determine whether a neural reranker can learn from the benchmark.
Before that training, test a predeclared rank-stratified weak sampler against
this recipe and inspect its feature/label distribution within training folds.

## Reproducibility

The audit replays plan, pair IDs and summary byte-for-byte. The learner
replays plan, five model states, held-out per-query metrics and summary
byte-for-byte. All293 source-enabled CPU tests and Ruff checks passed.
Only cached GPU retrieval results were needed, and both new jobs ran on CPU.

Local MLflow audit run is `63926fc4dcde4ef9ac8edf67532acb16`.
The learned baseline run is `f900bb6410f642d19b139f1e4dc4e83d`.
Each logs only a summary aggregate and evidence hashes, with scalar metrics
for the learned baseline. Raw pair IDs and models remain local.

```bash
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.pair_audit --output artifacts/m4/pair_audit_train500_v1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.pair_audit --output artifacts/m4/pair_audit_train500_replay_v1
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.pair_logistic --output artifacts/m4/pair_logistic_train500_v1
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.pair_logistic --output artifacts/m4/pair_logistic_train500_replay_v1
```

Choose new output paths for reruns. The summary aggregates are
[the audit](../experiments/results/m4_pair_audit_train500_v1.json) and
[the OOF learner](../experiments/results/m4_pair_logistic_train500_v1.json).
