# M4.13 — Rank-stratified weak examples

Changing the weak-example sampler raised grouped OOF nDCG@10 from **0.006309**
to **0.196417** with the same model, features and query folds. The paired gain
over the top-ranked sampler was **+0.190108**, group95% interval
**[+0.163281, +0.216495]**. Original hybrid scored **0.197016**. Against hybrid,
the new model's delta was **−0.000599**, interval **[−0.004695, +0.003286]**.
The primary promotion gate failed and hybrid remains the reference.

## Intervention fixed before scoring

The old sampler takes the first four unique unjudged candidates after
excluding own-positive normalized text aliases. The new sampler takes one
candidate from each band of original ranks 1–25, 26–50, 51–75 and 76–100.
Within each band, the smallest SHA256 of seed1729, a fixed sampler tag and
document ID determines the first admissible candidate. Own-positive IDs,
positive-text aliases and repeated weak text are excluded. A band without
an admissible example stays empty.

The experiment keeps StandardScaler plus balanced LogisticRegression C1,
the four lexical/retrieval features, five grouped folds, fitting eligibility
and candidate pools from M4.12. It retains the positive lower-bound gate
for paired OOF nDCG@10 versus hybrid. The sampling policy is written to
the plan before model fitting. The label status of weak pairs remains
unjudged. The training protocol uses each fitting query's published
positives and excludes held-query groups from model and scaler fitting.

Three jobs ran on the cached GPU retrieval results. Two new-sampler runs
checked reproducibility. A third run of the old sampler reproduced its
previous per-query metric file byte-for-byte, confirming the comparison
uses the same control. Each fitting fold has the same number of pairs
under both samplers. Only the chosen weak documents change.

## Outcomes

| Metric | Hybrid | Top-ranked sampler | Rank-stratified sampler |
| --- | ---: | ---: | ---: |
| nDCG@10 | 0.197016 | 0.006309 | 0.196417 |
| Recall@10 | 0.251133 | 0.010733 | 0.250133 |
| Recall@20 | 0.306767 | 0.026233 | 0.302767 |
| Recall@100 | 0.426433 | 0.426433 | 0.426433 |

Within fitting folds, positive examples have mean RRF scores about
0.0219–0.0225. The old weak examples average 0.0264–0.0267, whereas the
stratified examples average 0.0133–0.0134. The fitted RRF coefficient
changes from −0.70…−0.86 to +1.02…+1.13 in every fold. This controlled
sampling intervention supports the earlier diagnosis of sampling bias.
It also shows how strongly the learned model can rely on the original
retrieval signal. Independent semantic reranking value remains unestablished.

The new model's Recall@10 difference from hybrid is −0.001000, with
interval [−0.009372, +0.006793]. Recall@20 difference is −0.004000,
interval [−0.013026, +0.005010]. Candidate Recall@100 is preserved per query.

These estimates condition on the fixed policy and the previously used
training queries. The new experiment was motivated by an earlier training
failure. Published positive judgments are reused, and remaining unjudged
examples can contain relevant documents.

## Evidence and commands

Plans, model states, per-query metrics and summaries match byte-for-byte
between the two new runs. The original control's metric hash is
`dadc242a830a2e65cd9c9ded2e7cc23263fe922f86014ea69601c05aa136f579`.
All295 source-enabled tests passed, including rank-band selection, alias
exclusion, empty-band handling and deterministic behavior.

The local MLflow run is `4f9a511d36b24998ac844b8f8e51a7df`. It holds
the summary aggregate and scalar metrics. The aggregate includes paired
control comparisons, file hashes and per-fold feature means. Full model
states and per-query evidence remain local.
[Aggregate](../experiments/results/m4_pair_stratified_train500_v1.json)

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.pair_logistic --sampler stratified --output artifacts/m4/pair_stratified_train500_v1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.pair_logistic --sampler stratified --output artifacts/m4/pair_stratified_train500_replay_v1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.pair_logistic --sampler top --output artifacts/m4/pair_top_control_train500_v1
TEMPORALPROOF_REFERENCE_TESTS=1 uv run --frozen --extra tracking --extra dense --extra routing pytest -q
```

Choose fresh output paths for reruns. These logistic fits run on CPU using
existing candidates. A next controlled ablation can remove original rank
and RRF score from the stratified model and measure the contribution
from text similarities.
