# NC9-E auxiliary year-ablation result

Executed2026-12-10 after protocol/code commit0a7132a. Same40audited TimeQA human-train
articles,160questions/178answer annotations.148questions contain the frozen YEAR pattern.

| Condition | Paragraph-anchor nDCG10 | Recall10 |
|---|---:|---:|
|Original question|.473935|.754167|
|Year removed|.304452|.560417|

Original-minus-removed nDCG delta+.169482, paired40article-group95%CI
[+.119593,+.220985],2000draws/seed1729. Original wins73queries, loses13, ties74.
Single predeclared contrast, no model fitting or hyperparameter search. Existing
rank_bm25 baseline, same article paragraphs and published answer anchors in both arms.

The single strict exact-template/different-year pair has disjoint answer anchors,
but both original questions are NOT simultaneously correct at top1. It is retained
as a failure case; one pair cannot establish population historical correctness.

Conclusion: lexical year information matters for this selected within-article train
diagnostic. It does not establish a new temporal algorithm, complete passage relevance,
global-corpus retrieval quality, native valid-time handling or resilience to future
KB revisions. Answer character offsets are not validity intervals. That capability
requires a separate suitable-label test and remains open.

[Protocol](nc9_timeqa_year_probe_protocol.md),
[numeric export](../experiments/results/nc9_timeqa_year_probe_v1.json).
Raw rankings/outcomes ignored under artifacts/research_nc9_20261210/timeqa_year_probe.
Both file hashes, all160per-query nDCG/Recall values and the grouped interval were
independently replayed from saved ranks/published anchors and match exactly. No GPU
or new neural inference was used; NC9 CUDA training continued separately.
