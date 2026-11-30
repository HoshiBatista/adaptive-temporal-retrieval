# M4.9 — Character-trigram lexical retrieval

The fixed variant replaces whitespace-token BM25 with character-trigram BM25.
Both the lexical and dense retrievers contribute top100 to RRF at offset 60.
The final candidate budget is 100 distinct passages. The experiment uses the
same 500 training queries, 493 groups, corpus and published relevance judgments
as the preceding experiments.

## Method and measurement

NFKC normalization and case folding precede removal of whitespace. The tokenizer
emits overlapping three-code-point fragments across the resulting string.
Strings shorter than three characters supply one token. BM25 keeps k1=1.5,
b=0.75 and epsilon=0.25. The tokenizer is applied to corpus and query text
through the existing BM25 implementation. Source passages remain intact.

The E5 checkpoint and corpus embeddings are pinned by the original training
collection. New queries are encoded on the RTX 5060 Ti. Each query supplies a
single dense ranking to both lexical arms. The original whitespace hybrid is
recomputed and checked against the cached top100 IDs, ordering and scores.

The primary metric is full-qrel Recall@100. A positive lower bound of the
paired group-bootstrap interval is the predeclared training gate. Full-qrel
nDCG@10 and recall cutoffs provide secondary diagnostics. Group resampling uses
2,000 draws at seed 1729. Gold labels enter evaluation after both rankings are
generated. The original qrels are checked byte-for-byte.

The run writes its protocol before collection. The plan records the lexical
variant and input/output cutoff. Local output fields named `expanded` identify
the experimental arm inherited from the candidate-depth collector. In this
experiment both arms have depth100, and timing key `300` identifies the
character arm inherited from that collector's internal arm key.

## Outcomes

| Metric | Whitespace hybrid | Character hybrid | Paired delta | Group 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Recall@100 | 0.426433 | 0.429767 | +0.003333 | [−0.014240, +0.019933] |
| nDCG@10 | 0.197016 | 0.191396 | −0.005619 | [−0.015700, +0.004413] |
| Recall@10 | 0.251133 | 0.246300 | −0.004833 | [−0.018444, +0.009131] |
| Recall@20 | 0.306767 | 0.300867 | −0.005900 | [−0.022155, +0.012015] |

The character arm recovered positives for 16 of the reference's 211 empty
queries and lost all positives on 18 other queries. The empty-pool count became
213. There were 42 added and 35 displaced positive occurrences, with an average
74.056 shared IDs between the two top100 pools. On the original empty-pool
slice, mean Recall@100 was 0.043444 and two queries gained a top10 positive.
These slice measurements depend on the original baseline outcomes.

The primary confidence interval contains zero and the training gate failed.
Replacing the lexical channel with this fixed character representation did
not establish a quality advantage. The available judgments leave many corpus
passages unjudged, so every reported gain and loss is conditional on the
published qrels.

The first run built the character index in 1.172 seconds. Shared query
encoding, both lexical searches and dense retrieval averaged 462.664 ms/query,
with p50 446.912 and p95 693.634 ms at concurrency 1. This is the collection
cost of both arms. It does not isolate the runtime of the character hybrid
alone. Mean fusion time was 0.120 ms for the baseline and 0.063 ms for the
character arm.

## Reproduction

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.candidate_depth --character-lexical --output artifacts/m4/character_train500_v1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.candidate_depth --character-lexical --output artifacts/m4/character_train500_replay_v1
uv run --frozen --extra tracking --extra dense --extra routing python experiments/export_candidate_depth.py --run artifacts/m4/character_train500_v1 --replay artifacts/m4/character_train500_replay_v1 --output experiments/results/m4_character_train500_v1.json --mlflow
TEMPORALPROOF_REFERENCE_TESTS=1 uv run --frozen --extra tracking --extra dense --extra routing pytest -q
```

Use fresh output directories for reruns. The two arms share query encoding
and CPU retrieval in the collection timer. This measurement contains both
lexical searches. Individual end-to-end method latency remains unmeasured.
The corpus index build is recorded separately for the character variant.

Two independent GPU collections produced byte-identical plans, complete
experimental rankings, per-query evaluations and summaries. Timing files
are retained separately. All 288 source-enabled CPU tests passed, including
spacing normalization and retrieval checks. Local MLflow run
`4e29d89c11bd4243a919667b4631db07` contains the aggregate and scalar metrics.
[Aggregate](../experiments/results/m4_character_train500_v1.json)
