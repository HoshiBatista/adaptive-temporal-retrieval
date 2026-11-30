# M4.10 — Protected hybrid prefix and character-candidate union

The fixed union produced **Recall@100 0.436100**, compared with hybrid
**0.426433** on train500. The paired mean gain **+0.009667** had a source-group
95% interval of **[−0.004319, +0.024068]**. The predeclared positive-lower-bound
gate failed. The result supports retaining the original hybrid reference.

## Frozen construction and scope

The candidate function keeps the first 50 original hybrid IDs in their order.
It then fills to 100 with unique IDs from the character hybrid's top100, followed
by original hybrid candidates if filling is needed. Both inputs have exactly
100 unique IDs. The function consumes ranking IDs without relevance judgments.

The M4.9 rank file is pinned by checksum. The original train500 source manifest,
archive, query selection and split are also verified. The program writes its plan
before generating the union, and both rankings exist before gold enters evaluation.
The original qrels are checked against the published records. All 500 original
metric rows replay exactly.

The experiment uses the same 500 training queries in 493 groups and full 30,000
passage corpus. It reuses existing GPU-generated rankings. A deployable union
would still require both retrieval paths. This cached experiment does not
measure their combined runtime. Temporary rank-derived scores exist solely
to call the metric API. Original retrieval scores are not recombined or
calibrated in this experiment.

## Results

| Metric | Original hybrid | Union | Paired delta | Group 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Recall@100 | 0.426433 | 0.436100 | +0.009667 | [−0.004319, +0.024068] |
| nDCG@10 | 0.197016 | 0.197016 | 0 | [0, 0] |
| Recall@10 | 0.251133 | 0.251133 | 0 | [0, 0] |
| Recall@20 | 0.306767 | 0.306767 | 0 | [0, 0] |

The top50 protection guarantees identical ranking metrics at these smaller
cutoffs, independent of relevance labels. All are explicitly checked per query.
The candidate-recall result is the substantive measured outcome.

The union adds 37 positive occurrences and displaces 23. Of 211 previously
empty pools, 14 recover positives. Twelve other queries lose all positives.
The total empty-pool count falls to 209. Mean union Recall@100 on the original
211-query slice is 0.033965. The published qrels leave other passages unjudged.

Intervals use 2,000 paired group resamples at seed 1729. These are conditional
training diagnostics after earlier experiments on the same training queries.
The observed mean gain does not establish a population improvement.

## Reproduction and evidence

Two runs produced identical plans, full union ranks, per-query evaluations and
summaries. Their hashes are in the [aggregate](../experiments/results/m4_candidate_union_train500_v1.json).
All 290 upstream-enabled CPU tests passed. Ruff lint/format and diff checks passed.
The local MLflow run is `1fea5bcfb106480c96a7c9ddd29b8df2`. Its sole artifact
is the aggregate, with scalar metrics. Per-query ranks and labels remain local.

```bash
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.candidate_union --output artifacts/m4/candidate_union_train500_v1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.candidate_union --output artifacts/m4/candidate_union_train500_replay_v1
cmp artifacts/m4/candidate_union_train500_v1/summary.json artifacts/m4/candidate_union_train500_replay_v1/summary.json
TEMPORALPROOF_REFERENCE_TESTS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen --extra tracking --extra dense --extra routing pytest -q
```

Use fresh output paths. The experiment evaluated train only. The failed gate
keeps this candidate outside validation. Before further method changes, audit
whether published training positives and existing candidate negatives can
support a compact supervised reranker, with grouped query separation and
explicit handling of unjudged examples.
