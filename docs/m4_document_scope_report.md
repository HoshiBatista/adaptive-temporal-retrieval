# M4.19 — Temporal feature document-scope sensitivity

Applying the frozen date extractor to the complete shared corpus produced
OOF nDCG@10 **0.198011** on train500. The restricted M4.6 representative
scope scored **0.199088**. Full-minus-restricted is **−0.001078**,
paired source-group95% interval **[−0.002414, −0.000082]**.
Original hybrid scored **0.197016**, and the full-corpus model's primary
interval versus hybrid still contains zero.

The earlier positive incremental signal is sensitive to which documents
receive extracted features. Future inference checks should use a corpus
policy independent of training-query document membership. The higher
restricted-scope training score is retained as a diagnostic.

## Intervention and coverage before scoring

The complete corpus has30,000 original document IDs, including duplicate
texts. The frozen M4.6 parser is applied to each original passage. No
document relevance judgments determine this population. The parser
implementation, query-date policy and archive checksums are unchanged.

The earlier scope contains18,682 normalized-text representatives associated
with training records, excluding text shared with either held-out partition.
Its selected starts cover5,515 IDs. The full scope selects starts for8,887
IDs. Duplicate IDs now independently receive their passage's extracted
start where the parser finds one.

A coverage-only pass ran before fitting or evaluation, with the same plan
and extracted feature counts as the subsequent model run.

| Candidate-pair coverage | Restricted scope | Full corpus |
| --- | ---: | ---: |
| Comparable query/document days | 596 | 957 |
| Exact policy-day matches | 187 | 288 |
| Queries with comparable pairs | 37 | 37 |

Only train500 queries are evaluated. The full shared corpus includes
passages associated with validation/test records, as it has throughout
retrieval. Their text is used as unlabeled corpus input. Their query
outcomes and relevance judgments do not participate in feature construction
or model fitting. Shared-corpus evaluation remains transductive.

## Model and results

Keep all six features, rank-stratified weak sampling, scaler, logistic C1,
fitting eligibility and five query-group folds fixed. Models use the same
fitting queries and positive/weak pair counts. Changing document scope
changes temporal feature values and the resulting fitted coefficients.

| Metric | Hybrid | Restricted temporal model | Full-corpus temporal model |
| --- | ---: | ---: | ---: |
| nDCG@10 | 0.197016 | 0.199088 | 0.198011 |
| Recall@10 | 0.251133 | 0.254300 | 0.252300 |
| Recall@20 | 0.306767 | 0.304767 | 0.303100 |
| Recall@100 | 0.426433 | 0.426433 | 0.426433 |

Full-corpus minus hybrid nDCG delta is **+0.000995**, interval
**[−0.003432, +0.005382]**. The predeclared hybrid promotion gate fails.
Intervals use2,000 paired group resamples, seed1729. Candidate pools and
per-query Recall100 remain unchanged. The published qrels remain intact.

The scope contrast does not identify whether the change comes primarily
from duplicate-text coverage, newly processed document families, or
extractor errors. Training-text engineering and repeated comparisons on
the same500 queries remain limitations. Full-corpus scope is selected
for a coherent inference policy, without choosing the scope by training
quality.

## Reproduction

Two model runs replay plan, coverage, model states, per-query metrics and
summary byte-for-byte. The restricted control's per-query metrics reproduce
their original checksum. The first coverage pass has the same plan and
counts as both scored runs.

All307 source-enabled CPU tests passed. New tests verify corpus-ID
preservation, normalized shared-text exclusion in the old scope, label-free
population construction and scope validation. Ruff and diff checks pass.

These jobs use existing GPU-generated candidates and run extraction and
small-model fitting on CPU. Full models and per-query rows stay local.
Local MLflow `8268ad2a7e6945a490516307a718e7e9` contains the metadata
aggregate and scalar metrics.
[Aggregate](../experiments/results/m4_pair_corpus_scope_train500_v1.json)

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.pair_logistic --sampler stratified --temporal --document-scope corpus --coverage-only --output artifacts/m4/pair_corpus_coverage_train500_v1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.pair_logistic --sampler stratified --temporal --document-scope corpus --output artifacts/m4/pair_corpus_train500_v1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.pair_logistic --sampler stratified --temporal --document-scope corpus --output artifacts/m4/pair_corpus_train500_replay_v1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.pair_logistic --sampler stratified --temporal --output artifacts/m4/pair_corpus_restricted_control_v1
TEMPORALPROOF_REFERENCE_TESTS=1 uv run --frozen --extra tracking --extra dense --extra routing pytest -q
```

Choose fresh output directories. A next prospective check should first
audit remaining training-query groups outside the repeatedly evaluated
500 and the manually inspected query sample. Freeze the model and realistic
full-corpus feature policy before observing new query outcomes.
