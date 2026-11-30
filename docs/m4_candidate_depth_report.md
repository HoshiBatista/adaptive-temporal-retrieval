# M4.8 — Deeper RRF inputs at a fixed top100 budget

Expanding each RRF input from 100 to 300 increased mean Recall@100 from
**0.426433 to 0.434400** on train500. The paired gain of **+0.007967** had a
95% group-bootstrap interval of **[−0.002946, +0.019239]**. The predeclared
positive lower-bound gate failed, so the experiment ends at training and
hybrid depth100 remains the reference.

## Protocol

The single variant uses the same full 30,000-passage corpus, fixed 500 training
queries in 493 groups, whitespace BM25, multilingual E5-small and RRF offset 60.
The candidate lists keep 100 distinct passages. Each query uses one synchronized
E5 forward pass on the RTX 5060 Ti, the verified corpus embedding cache, and
exact CPU BM25 and FAISS scores. Each retriever's top300 list supplies the same
rank prefix for both RRF arms. The depth100 replay matches the recorded local
baseline artifact at every position and score for all 500 queries.

The protocol was written to the run directory before scoring. The primary metric
is published-qrel Recall@100. Confidence intervals pair each query with itself
and resample source groups 2,000 times at seed 1729. The experiment also measures
full-qrel nDCG and other recall cutoffs. Secondary comparisons are descriptive.
Candidate generation sees query and corpus text. The published binary judgments
are used afterward for evaluation, with a byte check against the cached qrels.

## Outcomes

| Metric | Depth100 | Depth300 | Paired delta | Paired group 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Recall@100 | 0.426433 | 0.434400 | +0.007967 | [−0.002946, +0.019239] |
| nDCG@10 | 0.197016 | 0.198408 | +0.001393 | [−0.002715, +0.005450] |
| Recall@10 | 0.251133 | 0.254467 | +0.003333 | [−0.005344, +0.012048] |
| Recall@20 | 0.306767 | 0.319767 | +0.013000 | [+0.002505, +0.024363] |

The two top100 lists share **88.074** IDs per query on average. The expanded
arm adds **25** judged-positive occurrences and removes **12**. Of the **211**
queries with zero positives in the reference pool, **14** recover at least one.
Recall@100 averages **0.030016** on this slice and no recovered positive reaches
top10. Conversely, **7** queries lose all positives. The net zero-positive count
drops from **211 to 204**. Query 2979 moves from zero to full candidate recall.
Query 1619 moves from full candidate recall to zero. These comparisons use the
available judgments, which leave other candidates unjudged.

## Cost

In the first serial run after three warmups, shared E5 query encoding and CPU
BM25/FAISS retrieval averaged **97.109 ms/query**. Mean RRF time was **0.119 ms**
at depth100 and **0.211 ms** at depth300. Both timings use the same upstream CPU
top300 extraction. Treat the difference as fusion cost in this setup. The two
arms have no independently measured end-to-end latency. The existing corpus
encoding is reused. BM25 build took **225 ms**, and checking and loading the
embedding cache plus building FAISS took **260 ms**. Peak PyTorch CUDA allocation
during query collection was **460.5 MiB**. The timing applies to this serial job
and excludes model loading, evaluation and file I/O.

## Reproduction

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.candidate_depth --output artifacts/m4/candidate_depth_train500_v1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.candidate_depth --output artifacts/m4/candidate_depth_train500_replay_v1
uv run --frozen --extra tracking --extra dense --extra routing python experiments/export_candidate_depth.py --run artifacts/m4/candidate_depth_train500_v1 --replay artifacts/m4/candidate_depth_train500_replay_v1 --output experiments/results/m4_candidate_depth_train500_v1.json --mlflow
TEMPORALPROOF_REFERENCE_TESTS=1 uv run --frozen --extra tracking --extra dense --extra routing pytest -q
```

Use fresh output paths for reruns. Per-query evaluations and candidate IDs stay
in ignored local artifacts. The second GPU run reproduced the plan, ranks,
per-query evaluations and summary byte-for-byte. Timing was kept for both runs.
Local MLflow run `aa24a48bd0c146beaeb22b9b0e0b76dd` holds the aggregate and
scalar metrics. All 286 source-enabled tests passed. [Aggregate](../experiments/results/m4_candidate_depth_train500_v1.json)
