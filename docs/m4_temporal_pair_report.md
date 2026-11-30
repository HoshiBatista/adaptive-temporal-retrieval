# M4.15 — Explicit policy-date features in the grouped learner

The temporal-feature model scored grouped OOF nDCG@10 **0.199088**.
Its non-temporal control scored **0.196417**, and original hybrid scored
**0.197016**. The paired gain against the matched control is **+0.002671**,
group95% interval **[+0.000339, +0.005338]**. Against hybrid the difference
is **+0.002073**, interval **[−0.002410, +0.006385]**. The predeclared
promotion gate versus hybrid fails.

This is an incremental positive signal against the matched learned control
on development training queries. It does not establish superiority over
hybrid or independent generalization.

## Fixed intervention

The model adds two features to the four-feature stratified logistic baseline.
The first records whether both a query policy-start day and an explicit
document start day are available. The second records their exact calendar-day
match. Missing either day yields [0,0], known unequal days [1,0], and equal
days [1,1]. No ingestion date supplies missing policy time.

Query dates use the frozen M4.4 parser and its unique explicit policy-day
selection. General as-of questions are outside this feature's eligibility.
Document dates use the checksum-pinned M4.6 extractor on its original
training-only normalized-text representatives. Other candidate IDs retain
unknown date features, including excluded duplicate IDs. Both parser
implementations and the preceding audit are hash-checked before use.

The plan fixes these six features before fitting. The StandardScaler,
balanced LogisticRegression C1, weak-negative sampler and five source-group
folds match M4.13. Fitting queries and positive/weak counts match the control
in every fold. All inference features derive from text and fast retrieval.
Model and scaler fitting exclude the held query groups. The corpus remains
shared as in the preceding experiments. The parsers were developed from
training text, which limits independence of these OOF diagnostics.

## Coverage and outcomes

Among 50,000 candidate pairs, **596** have comparable policy days and **187**
match exactly. Only **37 of 500 queries** have comparable pairs. No true
applicability labels are created from these dates. The availability feature
distinguishes missing information from known date disagreement.

| Metric | Hybrid | Non-temporal learner | Temporal learner |
| --- | ---: | ---: | ---: |
| nDCG@10 | 0.197016 | 0.196417 | 0.199088 |
| Recall@10 | 0.251133 | 0.250133 | 0.254300 |
| Recall@20 | 0.306767 | 0.302767 | 0.304767 |
| Recall@100 | 0.426433 | 0.426433 | 0.426433 |

Against the matched learner there are 12 query gains, 9 regressions and
479 unchanged nDCG values. The exact-match coefficient is positive in
every fold, approximately +0.10 to +0.23 after scaling. The availability
coefficient ranges from about −0.05 to +0.07. Retraining also changes
the other coefficients, so the intervention's effects can extend to
queries whose temporal features are unavailable.

Recall@10 versus hybrid has delta **+0.003167**, interval
**[−0.005333, +0.011741]**. Recall@20 has delta **−0.002000**, interval
**[−0.011643, +0.007378]**. All original candidate pools and per-query
Recall100 remain intact. Intervals use 2,000 paired source-group resamples,
seed1729, and condition on fixed predictions.

The matched-control interval is a secondary finding. These training queries
have supported several earlier experiments, and comparisons have no
multiple-testing correction. Keep the primary gate result and the limited
temporal coverage visible alongside the positive incremental estimate.

## Reproduction

Two temporal runs match byte-for-byte in plan, five fitted model states,
per-query metrics and summary. The repeated non-temporal control exactly
matches its prior per-query hash
`653b3a1da5af93a3f3e0ac2e28aa71d4f7b907e291d434efef4659c06317edf5`.

All299 source-enabled tests passed. Coverage includes unknown/unequal/equal
date encoding and explicit calendar-day matching. Ruff lint/format and diff
checks pass. These small logistic fits run on CPU using existing GPU
retrieval candidates. There was no new neural job.

Local MLflow `6cfe5279e20448ec8216a7087d8926f1` holds the aggregate and
scalar metrics. Full model states and per-query evidence remain local.
[Aggregate](../experiments/results/m4_pair_temporal_train500_v1.json)

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.pair_logistic --sampler stratified --temporal --output artifacts/m4/pair_temporal_train500_v1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.pair_logistic --sampler stratified --temporal --output artifacts/m4/pair_temporal_train500_replay_v1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.pair_logistic --sampler stratified --output artifacts/m4/pair_temporal_control_train500_v1
TEMPORALPROOF_REFERENCE_TESTS=1 uv run --frozen --extra tracking --extra dense --extra routing pytest -q
```

Choose fresh output paths. Next test a fixed label-independent shuffle of
the temporal columns within each candidate pool. This can check whether
the incremental signal depends on assigning the dates to their actual
passages while preserving query-level availability.
