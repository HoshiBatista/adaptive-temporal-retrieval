# M4.16 — Within-query temporal permutation control

The model with actual temporal features scored OOF nDCG@10 **0.199088**.
The shuffled-feature control scored **0.196015**, and the non-temporal
control scored **0.196417**. Actual minus shuffled is **+0.003073**,
paired source-group95% interval **[+0.000011, +0.006411]**. The lower bound
is close to zero. The result is conditional on this one fixed permutation
and the previously studied training selection.

## Control specified before fitting

For each query, jointly permute the two temporal columns across its100
candidate rows with NumPy SeedSequence([1729, query_id]). The pair of
availability/match indicators moves as a unit. This preserves the
query-level counts of unknown, known-nonmatching and known-matching states.
The permutation consumes no labels and is fixed in both training and
held-query inference. It is a diagnostic synthetic feature assignment.

Retain the same original candidate ordering, four other features,
stratified weak sampler, scaler/model, training eligibility and five
grouped folds. Fit scalers and models on fitting groups only. The
actual-feature control is re-executed and its per-query metric file
matches M4.15 exactly. Fitting queries, held-query membership and pair
counts match between actual and shuffled arms.

The shuffled arm still has596 comparable pairs,187 exact-match indicator
rows and37 queries with available comparisons. It changes which passage
receives each pair of indicators. Because availability and match move
together, this experiment cannot isolate the match indicator's contribution
from the availability indicator's contribution.

## Results

| Method | nDCG@10 | Recall@10 | Recall@20 | Recall@100 |
| --- | ---: | ---: | ---: | ---: |
| Hybrid | 0.197016 | 0.251133 | 0.306767 | 0.426433 |
| Non-temporal learner | 0.196417 | 0.250133 | 0.302767 | 0.426433 |
| Actual temporal learner | 0.199088 | 0.254300 | 0.304767 | 0.426433 |
| Joint temporal shuffle | 0.196015 | 0.248833 | 0.300967 | 0.426433 |

Shuffled minus non-temporal nDCG is **−0.000402**, interval
**[−0.002111, +0.001320]**. Shuffled minus hybrid is **−0.001000**,
interval **[−0.005167, +0.003142]**. Its promotion gate fails, as did
the actual model's primary hybrid comparison in M4.15.

Intervals use2,000 paired source-group resamples, seed1729. They condition
on the fixed fitted OOF predictions and chosen permutation. This is not a
multi-permutation null distribution or a multiplicity-corrected test.
The secondary actual-versus-shuffled interval is borderline. Temporal
extractors were developed from training text and cover only37 queries.
The document scope is still M4.6's training representatives, which also
limits generalization of feature availability.

## Verification and reproduction

The two shuffled runs have identical plan, model states, per-query
evaluations and summary. The actual-feature control reproduces the
previous per-query hash
`e951904bb72ce6b16ced60c1cfaffae7e4570236d7d2a31ed526f55618b1acd8`.
All301 source-enabled CPU tests passed. New tests verify joint state
preservation, deterministic query-specific assignment, unchanged unknown
values and invalid-shape rejection. Ruff and diff checks pass.

All jobs use existing GPU candidate outputs and fit the small logistic
models on CPU. Local MLflow run
`ab012bb9026a4b1fbbd922461b46c34f` holds the summary aggregate and scalar
metrics. Full models and per-query evaluations stay local.
[Aggregate](../experiments/results/m4_pair_shuffled_train500_v1.json)

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.pair_logistic --sampler stratified --temporal --shuffle-temporal --output artifacts/m4/pair_shuffled_train500_v1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.pair_logistic --sampler stratified --temporal --shuffle-temporal --output artifacts/m4/pair_shuffled_train500_replay_v1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.pair_logistic --sampler stratified --temporal --output artifacts/m4/pair_shuffled_actual_control_train500_v1
TEMPORALPROOF_REFERENCE_TESTS=1 uv run --frozen --extra tracking --extra dense --extra routing pytest -q
```

Use fresh output paths. A next control should preserve availability at its
original passage and permute only match values among known-date candidates.
This would test the narrower contribution of date equality. An eventual
held-out evaluation also needs a clear inference-time document-scope policy.
