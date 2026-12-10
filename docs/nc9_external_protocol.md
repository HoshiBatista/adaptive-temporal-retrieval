# NC9-D confirmation protocol — frozen before retrieval inference

2026-12-10. Structural audit saw labels for ID/schema/overlap checks, never retrieval
outcomes. Audited1101queries/1097groups across history/hsm/politics, all eligible under
the fixed exclusion rules. This is locally unused retrieval evaluation, not a claim
that the benchmark is globally unseen or proves semantic independence.

Same pinned corpora and published binary gold_ids. No answer generation/judge.
Primary full corpus, NOT gold-negative-masked. Official masked comparison remains TBD.
Unknown/unjudged passages treated as unjudged-negative for these retrieval metrics;
this does not establish factual irrelevance. qrels completeness is not assumed.

Fixed methods: English Porter/unicode61 SQLite FTS5 BM25; pretrained multilingual
E5-small dense and BM25/E5 RRF; N1-inner0 Company-trained E5 dense and same RRF;
pretrained MiniLM CE fusion; Company N1-inner0 CE direct head100; Company CE global
fusion alpha.25; fixed fused prefixes25/50; learned mean-target full-feature Ridge
budget policy; simple low-hybrid-margin policy. RRF offset60, each component top300,
fused top300; expensive arms share tuned-hybrid head100. Tail remains unchanged.
Both CE bases and E5 model revisions already checksum-pinned locally; weights bound
in the committed external plan. No external fitting/HPO/threshold calibration.

SQLite FTS5 is a disk-backed existing BM25 implementation to bound RAM on this15GiB
host. Fixed k1=1.2,b=.75, Porter/unicode61, OR of quoted word tokens, match ties by rowID;
fill nonmatches at0score by rowID. Raw text preserved for neural arms. This differs
from official Lucene tokenization/k1=.9,b=.4; never claim official BM25 reproduction.
No product schema/backend is changed. Dense exact cosine uses existing FAISS adapter.
E5 query128/passage512 tokens, batch64; CE pair384/batch64; CUDA FP32/eager/TF32off.
Full documents beyond those limits are truncated; no silent retrieval of later chunks.

The external Ridge policy is fixed NOW, irrespective of NC9 diagnostic scores: alpha1,
median+indicators/standardization, full pre-deep allowlist, train on all409Company train
queries with mean gain targets from three full1241 CE388step trajectories (each query
excluded from all teacher fits). This is a declared refit for external transfer, separate
from NC9's275/134diagnostic split. Save model/threshold hashes BEFORE external inference.
Threshold=max(0, training-prediction75th percentile), strict greater-than. Low-margin
rule uses training hybrid_relative_margin25th percentile. Report actual external route
fractions: training calibration is not a guaranteed external budget. Never feed CE
scores, gold IDs, exclusion masks or external outcomes into routing. Missing dates
remain unknown; version/time proxies are not valid-time labels.

Three primary contrasts, query-weighted pooled nDCG10 with paired group bootstrap
2000draws/seed1729, Bonferroni across3 (98.3333%):

1. tuned hybrid minus zero-shot hybrid;
2. tuned global fusion minus tuned hybrid;
3. learned policy minus its own-route-fraction random expectation.

Random expectation is an offline comparator fast+actual_fraction*(deep-fast), not
an inference feature or a selected lucky random seed. Report all directions, harmful
query counts, Recall10/100, per-domain and macro means descriptively, actual route
fractions and100×fraction CE-pair proxies. Fixed25/50prefix controls included. No claim
of equal milliseconds, p95, non-inferiority or live adaptive savings from cached routing.
Domain breakdowns are descriptive; no winner selection or new confirmatory families.

Deterministic binary nDCG parity must pass against sklearn's independent implementation
on missing-positive cases; this is metric-level parity, not official full-protocol parity.
All ranks/CE logits/decisions saved before metrics. No rerun or selection based on final
scores; stop on failure/timeout/drift and preserve partials.

Sequential after NC9 finishes successfully; never share GPU with its training.
Prepare raw root `artifacts/nc9_external_v1`; no downloads. Runtime cap3hours AFTER
the NC9 wait, separate wait cap2hours. This is a resource cap, not a measured ETA;
753705documents require two encoder passes, disk sparse indexes and two CE sweeps.
Record stage durations/peak VRAM separately; local setup timings are not online latency.
No other new GPU experiments automatically follow this confirmation.
