# R1 — Where does retrieval quality get lost? Error decomposition on development data

R1 measures where whitespace BM25 loses quality on Company Policies before any new model
is trained. **First-stage candidate generation is the dominant loss:** 978 of 2,058 train
queries (47.5%) have no published positive in the BM25 top100. Only 12.3% of nonrelevant
top10 passages are record-local version siblings, and 8.3% have character-trigram Jaccard
≥0.5 with a positive. Text-identity label conflicts cap nDCG@10 at **0.979**, so they explain
little of the gap. Inside the record-local "oracle pool", selecting the right version is a
second, separable gap: BM25 0.712 versus a 0.979 ceiling. Explicit-date overlap adds
**+0.0147** [+0.0103, +0.0195]. Insertion-time recency **hurts** by −0.0182
[−0.0286, −0.0073].

These are diagnostics over development partitions. Nothing here is a final-test result.
The test partition is refused in code. No model is fitted and no neural inference runs.

## Protocol

- Data: pinned TimelyRAG archive `a006481f…247ad`, frozen split `4aab9585…6fa7`. Train
  2,058 queries/1,994 groups; validation 495/462. Full 30,000-passage domain corpus.
- First stage: the existing CPU `BM25Retriever` (whitespace tokens, k1 1.5, b 0.75), the
  same ordering as M1 (score descending, ID ascending), top100 pool.
- **Corpus text-identity ceiling.** Group corpus passages by exact normalized text
  (`splits.normalize`: NFKC, casefold, collapsed whitespace). A ranker that sees only
  passage text must give identical texts the same score. The best such ranker orders
  groups by positive density, and ties are broken at random. Expected nDCG@10 is then
  computed exactly, with no sampling. Normalization uses all published positives, as in M1.
- **Oracle pool (diagnostic only).** Rank only the query's own ten `docs_ko` passages.
  Every published positive lies inside it, so this isolates version selection from
  candidate generation. Record membership is a label-derived construct, so it is never
  an inference input.
  Pool rankers are: BM25 score; known-at recency (latest insertion ≤ query insertion,
  then later, then unknown); and explicit-date overlap. Date overlap counts shared
  `(precision, lower bound)` explicit mentions from the frozen M4.4 parser
  `ko_query_date_roles_v1`. All rankers break ties by BM25 score, then ID. The pool also
  reports an analytic random expectation and the pool text-identity ceiling.
- **Top10 confusion.** For each nonrelevant top10 passage, the report records whether it
  belongs to the query's own record and its maximum character-trigram Jaccard (whitespace
  removed) to any positive. Thresholds 0.3/0.5/0.7 were fixed before the run.
- Intervals: group bootstrap over split groups, 2,000 draws, seed 1729 (the existing
  `grouped_interval`). Contrasts are paired per query.

## Results

| Metric (mean, group 95% interval) | Train (2,058) | Validation (495) |
|---|---:|---:|
| BM25 nDCG@10 | 0.1686 [0.1567, 0.1806] | 0.1599 [0.1373, 0.1848] |
| BM25 Recall@100 | 0.3736 [0.3551, 0.3918] | 0.3689 [0.3320, 0.4073] |
| Corpus text-identity ceiling nDCG@10 | 0.9793 [0.9767, 0.9818] | 0.9755 [0.9697, 0.9809] |
| Queries: positive in top10 / pool only / none in pool | 709 / 371 / 978 | 169 / 86 / 240 |

Oracle-pool version selection (ten passages per query, all positives present):

| Pool ranker | Train nDCG@10 | Train Success@1 | Validation nDCG@10 |
|---|---:|---:|---:|
| Random (expected) | 0.5965 | 0.2497 | 0.5965 |
| Known-at insertion recency | 0.6932 | 0.4257 | 0.6815 |
| BM25 | 0.7115 | 0.4879 | 0.7069 |
| Explicit-date overlap → BM25 | **0.7262** | **0.5126** | **0.7195** |
| Text-identity ceiling | 0.9793 | 0.9684 | 0.9755 |

Paired pool contrasts against BM25, nDCG@10: date overlap +0.0147 [+0.0103, +0.0195]
on train and +0.0127 [+0.0027, +0.0219] on validation. Recency −0.0182 [−0.0286, −0.0073]
on train and −0.0253 [−0.0461, −0.0046] on validation.

Top10 confusion (train, 19,492 nonrelevant top10 occurrences): same-record siblings 12.3%;
Jaccard ≥0.3 / 0.5 / 0.7 to a positive 12.8% / 8.3% / 5.7%. Validation is similar
(11.4%; 13.3% / 7.8% / 4.7%).

A separate scratch probe looked at 400 hash-selected train queries. Its code is not
committed, and it is exploratory only. Nonrelevant top10 passages from other train
records come from queries with median character-trigram similarity **0.26** to the
issuing query. Only 53 of roughly 2,300 exceed 0.7. Near-duplicate queries with
disjoint judgments therefore do not explain most first-stage errors. Retrieved
passages belong to topically related but different policy clusters.

Per-category train BM25 nDCG@10 ranges from 0.126 (historical/retrospective) to 0.219
(emergency/temporary). Implicit-time-context queries have the weakest pool date-overlap
result, 0.687, consistent with having fewer explicit dates to match.

## Interpretation and consequences for the research plan

1. **The bottleneck is candidate generation.** No reranker can recover the 47.5% of train
   queries with no positive in the BM25 top100. Before investing in a stronger reranker,
   the first stage must improve. Candidates are a morphology-aware Korean BM25 and an
   in-domain fine-tuned bi-encoder, trained on the train split only with mined hard negatives.
2. **Version selection is a real, separable second gap**, worth about 0.27 pool nDCG. A rule
   matching explicit dates recovers only a small, significant part of it. Insertion time is
   not a usable proxy for applicability here, and it is mostly constant per query
   (66 distinct values across 2,058 train queries). A cross-encoder fine-tuned with sibling
   versions as hard negatives targets this gap directly.
3. Zero-shot rerankers underperformed hybrid in M3. That is consistent with both findings:
   they see the same incomplete pools, and they are not trained to discriminate versions.
4. Label noise from identical texts is about 2% of nDCG@10 and does not limit realistic
   improvements.

## Limitations

- BM25 is the only first stage analyzed. The hybrid/E5 pool decomposition needs encoder
  inference and remains TBD on this workstation.
- Oracle-pool scores are optimistic by construction and are not comparable to corpus-level
  metrics. They measure version selection conditional on perfect candidate generation.
- Validation has been observed in earlier milestones. These are development diagnostics,
  not held-out evidence. Thresholds and rankers were fixed before the run, but the
  hypotheses were formed after inspecting four train records.
- Unjudged passages are not proven negatives. "Topical confusion" describes retrieval
  behaviour under published labels, not a claim that those passages are irrelevant.

## Reproduction

```bash
uv run --frozen temporalproof-audit --download   # pinned archive, once
OMP_NUM_THREADS=1 uv run --frozen python -m temporalproof.evaluation.error_decomposition \
  --output artifacts/r1/r1_error_decomposition_v1.json \
  --per-query artifacts/r1/r1_per_query_v1.jsonl
uv run --frozen pytest -q tests/test_error_decomposition.py
```

One run took 154 s of single-thread CPU on macOS 26.5.1 arm64 with CPython 3.12.13.
The aggregate summary is committed at
[`experiments/results/r1_error_decomposition_v1.json`](../experiments/results/r1_error_decomposition_v1.json).
Per-query rows stay in ignored `artifacts/`.
