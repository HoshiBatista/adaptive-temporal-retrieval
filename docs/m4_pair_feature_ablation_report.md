# M4.14 — Pair-feature ablation

The text-only logistic reranker scored grouped OOF nDCG@10 **0.141391**.
The same model using only inverse fast rank and RRF score scored **0.197016**,
equal to hybrid. All four features together reproduced **0.196417**.
These experiments identify substantial dependence on the original retrieval
signals in the preceding learner.

## Fixed experimental arms

Before fitting, two ablations were specified alongside the full-feature
control. The text arm uses word-set and character-trigram Jaccard similarity.
The retrieval arm uses inverse original rank and RRF score. All arms keep
the rank-stratified weak sampler, positive/text-alias exclusions, training
query eligibility, StandardScaler, balanced logistic regression C1, and
five query-group folds from M4.13. Each scaler and model fits its training
groups only. All 500 held-out predictions are retained.

The original candidate pool and qrels remain the evaluation reference.
Within each fold, the fitting queries, held queries and positive/weak counts
match exactly across all three arms. No hyperparameter selection occurs.
The full-feature control's per-query metrics match the preceding experiment
byte-for-byte. The text and retrieval arms each have independent exact
replays of their plans, models, per-query metrics and summaries.

## Results

| Metric | Hybrid | Retrieval features | Text features | All features |
| --- | ---: | ---: | ---: | ---: |
| nDCG@10 | 0.197016 | 0.197016 | 0.141391 | 0.196417 |
| Recall@10 | 0.251133 | 0.251133 | 0.182067 | 0.250133 |
| Recall@20 | 0.306767 | 0.306767 | 0.242533 | 0.302767 |
| Recall@100 | 0.426433 | 0.426433 | 0.426433 | 0.426433 |

Text minus all-feature nDCG is **−0.055026**, paired source-group95%
interval **[−0.072652, −0.037634]**. Text minus hybrid is **−0.055625**,
interval **[−0.073916, −0.037419]**. All features minus retrieval features
is **−0.000599**, interval **[−0.004695, +0.003286]**. Intervals use
2,000 paired group resamples, seed1729, with fixed OOF predictions.

Both standardized retrieval coefficients are positive in every fitting
fold. Since inverse rank strictly decreases down the baseline and RRF score
is nonincreasing, their positive linear combination preserves baseline
order. Thus the retrieval arm's equality has a direct structural explanation.
Its model does not create new relevance ordering in this setting.

The result applies to these two lexical similarities and this linear model
under the weak sampling protocol. It does not assess a trained neural text
encoder. The published corpus's incomplete judgments and repeatedly studied
training selection continue to limit interpretation. The promotion gate
versus hybrid fails for both ablations, and the stage stays on training.

## Evidence

All297 source-enabled CPU tests passed. Tests verify text-feature invariance
to rank/score, retrieval-feature invariance to text, and reconstruction of
the full feature vector. Ruff and diff checks pass. These jobs used cached
GPU candidate lists and fitted the small models on CPU.

Local MLflow run `268c5fd734e24618884ce1f8a0d601b6` holds the aggregate
and scalar metrics. Full model states and per-query rows remain local.
The [aggregate](../experiments/results/m4_pair_feature_ablation_train500_v1.json)
records paired comparisons and replay hashes.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.pair_logistic --sampler stratified --feature-set text --output artifacts/m4/pair_ablation_text_train500_v1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.pair_logistic --sampler stratified --feature-set retrieval --output artifacts/m4/pair_ablation_retrieval_train500_v1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.pair_logistic --sampler stratified --feature-set all --output artifacts/m4/pair_ablation_all_train500_v1
```

Repeat the two ablation commands with fresh output directories to check
their complete replay. Next a fixed addition of explicit policy-date
features can be tested against the full-feature control using the pinned
query and document parsers. Missing dates should retain an availability
indicator, and exact policy-start matches should keep their limited meaning.
