# Fixed-gate final comparison protocol v1

This protocol freezes the hybrid-versus-fixed-gate comparison before final-test
outcomes. The machine-readable specification is
[experiments/configs/m4_fixed_gate_final_v1.json](../experiments/configs/m4_fixed_gate_final_v1.json),
SHA256 `758f3fe4cdd58639b1b5d411df360b039ee0569bac11f0abeabe2876e1ff156b`.
M4.25 verifies it with live GPU retrieval on known training queries. It does
not evaluate final test. Future implementation must verify this hash and its
pinned inference modules/model artifacts before collecting test predictions.

## Scope and provenance

Use the pinned Company Policies archive and custom grouped split from M1,
all 30,000 shared unlabeled passages and all 447 final-test queries. This is
query-held-out evaluation, not domain/corpus/time separation. Dataset rights,
incomplete relevance judgments, residual semantic overlap and unknown valid
time retain the documented limitations. Insertion time is not applicability.

The query/document parsers were developed using training data. M4.20 weights
were fitted only on canonical train500. The date gate was motivated by M4.21
validation failures. M4.23 validation gain over hybrid was inconclusive and
Recall10 was lower. M4.24 found train500 influence sensitivity. Record all
these facts beside any test outcome. Do not refit, tune, replace the primary
contrast or choose a different subset after opening final-test outcomes.

## Frozen ranking

Use BM25Okapi k1=1.5, b=0.75, epsilon=0.25, Python str.split tokenization;
multilingual-e5-small revision 614241f622f53c4eeff9890bdc4f31cfecc418b3,
FP32 eager attention, prefixes and mean/L2 pooling from the pinned implementation,
maximum length512; FAISS exact cosine search. Reuse the checksum-verified full
corpus embedding cache. Collect top100 from BM25 and dense, fuse with equal
RRF offset60 and return top100. Break ties by document ID ascending.

Compare hybrid, always-temporal and gated-temporal over identical pools.
Use the exact M4.20 six-feature linear state (model SHA in the specification),
including standardization and deterministic score/doc-ID ordering. The gate
is exactly M4.22: a unique explicit policy-day target in the query AND any
known candidate rule-start day. It uses no judgments or realized model results.
A closed gate returns hybrid unchanged and skips pair-feature construction.
An open gate ranks all100 candidates. Unknown dates remain unknown.

## Outcomes and interpretation

The sole primary quality contrast is **gated minus hybrid full-qrel nDCG@10**.
Published positive document IDs define binary relevance. Compute paired group
bootstrap intervals with seed1729, 2000 draws and query-weighted means. A
positive lower bound is the declared primary success condition. Report the
point estimate, interval, per-query gains/regressions and failure cases for
any result. Report Recall10/20/100, always-minus-hybrid and gated-minus-always
as secondary. Reference-prefix nDCG is descriptive; it never replaces full-qrel
normalization. Secondary contrasts do not select the winning hypothesis.

Save inference predictions before metric computation or comparison with old
predictions. Keep qrels/raw text/ranked IDs/weights local. Report candidate
coverage separately; reranking cannot repair absent top100 positives.
No generated-answer or automatic answer-invalidity claim follows from this test.

## Runtime and resources

Run on the reference RTX5060Ti16GB with cached indexes/model resident, concurrency1,
OMP/MKL/OpenBLAS threads1, three warmup queries. Independently execute full
retrieval for each method and rotate method order across queries. Measure
wall-clock retrieval, postprocessing and total per request; GPU encode includes
synchronization. No raw text/rank serialization or metric evaluation enters
request timing. Separate feature/date-cache preparation, BM25 build, dense
cache verification/index construction and encoder startup from request latency.

Record mean, p50, p95 and sequential requests/second. Repeat collection for
reproducibility of ranks/quality and expose both timing runs. Report peak encoder
allocated/reserved VRAM separately; this is not whole-process CPU/GPU profiling.
These sequential local timings are not concurrent service load tests. Routing
counts measure a lightweight linear scorer, not an expensive cross-encoder.
Do not infer the thesis's adaptive expensive-reranking contribution from a
positive cheap-scorer outcome alone.

## Execution boundary

The train smoke selects the first100 remaining-training groups ordered by
SHA256("M4.25:" + group_id), includes all their queries and verifies M4.20
rank parity. It is a reproducibility test with known outcomes, not independent
confirmation or a basis for choosing a new gate. Keep the frozen protocol
and smoke's negative outcomes together. A subsequent final-test collector
must use all447 test IDs from the frozen split, verify fitting-group separation,
and retain failed runs and any collection corrections with explicit provenance.

## Execution record — M4.26

The machine-readable protocol and its hash remain unchanged. The all447 test
comparison was executed and replayed; the primary interval includes zero.
See the [final-test report](m4_final_gate_test_report.md). Test outcomes are
now observed. Earlier execution-boundary language records the pre-evaluation
plan; it does not make this test available for new independent model selection.
