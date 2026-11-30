# M4.20 — Frozen model confirmation on remaining training groups

The frozen temporal model scored nDCG@10 **0.190504** on **1,458 queries
in 1,441 groups** outside the original train500 and recorded manual-query
inspection groups. Hybrid scored **0.187935**. The paired gain was
**+0.002569**, source-group95% interval **[+0.000714, +0.004544]**.

The non-temporal learned control scored **0.188990**. Temporal minus
non-temporal was **+0.001515**, interval **[+0.000415, +0.002660]**.
Both primary and incremental contrasts are positive under this local
prospective outcome protocol.

## Selection fixed before outcomes

The original500 fitting-query IDs are pinned by the immutable collection.
Confirmation excludes every training group intersecting those IDs,
the40 M4.4 manually inspected queries, or the first50 original records
used in M0 sampling. Group exclusion is applied before selecting queries.

The first selection-only run produced the same plan as both full runs.
Membership is fixed without relevance-based filtering. The remaining
query set has118 explicit policy-day queries under the frozen parser.
None of its query groups supplies supervised fitting pairs.

This set belongs to the existing training partition. Its query text
had previously been processed automatically during M4.4 date auditing.
Its passages remain part of the shared corpus. The new boundary concerns
fitting groups and prospectively evaluated retrieval outcomes. Grouping
covers exact/template/near queries and shared exact passages, with residual
semantic-family leakage risk.

## Models frozen before new query collection

Fit one full-data scaler and logistic model for each arm on original
train500. As before, only fitting queries with retrieved positives supply
training pairs. The final fit has1,663 pairs, including507 published
positives and1,156 unjudged weak examples. The weak sampler, C1 balanced
logistic model and original four features follow M4.13. The temporal arm
adds availability and exact policy-start match.

Use full-corpus date extraction from M4.19 with its frozen parser code.
Both model states are saved before confirmation retrieval begins.
No refitting or operating-point selection uses confirmation outcomes.

E5 query encoding runs on the RTX5060Ti with pinned local assets and the
verified corpus embedding cache. BM25 and FAISS provide top100 inputs to
RRF offset60 over all30,000 passages. Three fitting queries verify source
rank/score parity before collecting the new queries. Each confirmation
query is ranked by both frozen models on the same candidate pool.
All prediction IDs are saved before evaluating confirmation judgments.

## Quality on the confirmation set

| Metric | Hybrid | Non-temporal frozen model | Temporal frozen model |
| --- | ---: | ---: | ---: |
| nDCG@10 | 0.187935 | 0.188990 | 0.190504 |
| Recall@10 | 0.232922 | 0.234522 | 0.236694 |
| Recall@20 | 0.284362 | 0.285505 | 0.287734 |
| Recall@100 | 0.406699 | 0.406699 | 0.406699 |

The non-temporal model's nDCG delta versus hybrid is **+0.001055**,
interval **[−0.000642, +0.002668]**. Temporal Recall@10 delta is
**+0.003772**, interval **[+0.000230, +0.007809]**. Its Recall@20
delta is **+0.003372**, interval **[−0.000972, +0.007602]**.
Candidate Recall100 remains identical per query.

Intervals use2,000 paired source-group resamples at seed1729 and condition
on the frozen fitted models. Candidate pool recall limits the quality
ceiling. Unjudged examples used in training and evaluation remain
uncertain. These results support this lightweight temporal-ranking
candidate under the local protocol. The adaptive expensive-reranker
contribution remains open.

## Verification and reproduction

Two complete collections match byte-for-byte in selection/protocol,
frozen model states, all prediction IDs, per-query evaluations and
summary. GPU allocator profiles are recorded separately. No service
latency or new end-to-end throughput is claimed. All309 source-enabled
CPU tests passed, including full-group exclusion and order-independent
confirmation membership. Ruff and diff checks pass.

Frozen model states SHA256 is
`3558945aaf7b70019779187b93ed4ca8c85ad07d34468f2256c60e10a0511110`.
Plan SHA256 is
`ff5f328c234ded9690bfc70cedae8a2ea0bb0f13c5633321079383982b0b1915`.

Local MLflow run `a974a595b1f84ade8c9b7724b05d2780` contains the
summary aggregate and scalar metrics. The raw models, predictions and
per-query evaluations stay local.
[Aggregate](../experiments/results/m4_confirmation_train_remaining_v1.json)

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.confirmation --select-only --output artifacts/m4/confirmation_selection_v1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.confirmation --output artifacts/m4/confirmation_train_remaining_v1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.confirmation --output artifacts/m4/confirmation_train_remaining_replay_v1
uv run --frozen --extra tracking --extra dense --extra routing python experiments/export_confirmation.py --run artifacts/m4/confirmation_train_remaining_v1 --replay artifacts/m4/confirmation_train_remaining_replay_v1 --output experiments/results/m4_confirmation_train_remaining_v1.json --mlflow
```

Choose fresh output paths. The exporter checks the pre-outcome selection
at its recorded local path. Retain the model-state hashes for the next
frozen validation495 comparison. Use the full-corpus inference policy,
retain original candidate pools/ties and avoid further fitting from
validation outcomes. That development validation set was used by earlier
experiments and carries its existing limitations. Final test stays closed.
