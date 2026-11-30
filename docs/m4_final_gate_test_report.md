# M4.26 — Frozen-protocol final test on all447 Company Policies queries

The primary success criterion is **not met**. Fixed-gate nDCG@10 is
**0.188200** versus hybrid **0.186293**, delta **+0.001907**, paired-group
95% interval **[−0.000850, +0.005218]**. A positive point estimate does not
establish a quality advantage. Always-temporal scores **0.190150**; its
secondary interval versus hybrid also includes zero.

This is the first final-test evaluation of the exact M4.25 comparison.
Weights, date parsers, routing rule, pools and primary contrast stayed fixed.
The gate was motivated by earlier validation failures. Test outcomes are now
observed: future model/policy selection requires new independent evaluation.
No tuning follows from this result. The thesis's adaptive expensive-reranker
advantage remains unestablished; this comparison uses a cheap linear scorer.

## Frozen collection and split safeguards

Protocol SHA256 is
`758f3fe4cdd58639b1b5d411df360b039ee0569bac11f0abeabe2876e1ff156b`.
See the [protocol document](m4_final_comparison_protocol.md) and
[pinned specification](../experiments/configs/m4_fixed_gate_final_v1.json).
The collector verifies the archive/split, original source-pool manifest/config,
M4.20 model/fit-plan hashes and pinned ranking/parser implementations. It
checks the canonical train500 fit IDs before any final-test inference.

All **447 queries / 435 frozen test groups** are selected; their groups do
not intersect fitting groups. Full-corpus shared unlabeled features and
embeddings cover all30,000 passages. The split is query-held-out, not a
corpus/domain/time split; prior raw-data audits and residual semantic overlap
remain limitations. No test labels or realized reranker outcomes enter routing
or feature construction. Query/document insertion time is not applicability.

The existing RTX5060Ti E5 encoder and verified dense corpus cache are reused.
For each query, all three modes independently execute E5 query embedding,
FAISS cosine search, BM25 and RRF (depth100, offset60), then their fixed
postprocessing. Method order rotates, with3 warmup queries per method,
concurrency1 and OMP/MKL/OpenBLAS threads1. Inference predictions are saved
before qrel-based metric computation. No training, new model download or
corpus embedding build occurs.

Independent retrievals must match exactly within each query. The top100 pool
is identical across methods; closed gates retain hybrid ordering exactly.
The rule invokes the six-feature frozen temporal model for **42/447 (9.40%)**
queries; all others bypass its pair-feature construction and scoring.

## Quality and failure cases

| Method | nDCG@10 | Recall@10 | Recall@20 | Recall@100 |
| --- | ---: | ---: | ---: | ---: |
| Hybrid | 0.186293 | 0.246682 | 0.302834 | 0.427461 |
| Always temporal | 0.190150 | 0.250224 | 0.302703 | 0.427461 |
| Fixed gate | 0.188200 | 0.247614 | 0.303356 | 0.427461 |

| nDCG contrast | Delta | Paired-group95% interval |
| --- | ---: | ---: |
| Gated − hybrid (primary) | +0.001907 | [−0.000850, +0.005218] |
| Always − hybrid (secondary) | +0.003857 | [−0.000163, +0.008272] |
| Gated − always (secondary) | −0.001950 | [−0.004999, +0.000942] |

Each interval resamples435 whole query groups2000 times at seed1729, with
query-weighted means. The predeclared primary requires a positive lower bound;
it fails. Do not replace it with a favorable secondary contrast. Reference-
prefix nDCG is descriptive and separately stored; it never replaces full-qrel
normalization. ID judgments are incomplete; unjudged candidates are not
established irrelevant. These scores do not evaluate generated answers.

Against hybrid, the gate improves9 queries, regresses5 and leaves433 unchanged.
Largest gains are IDs2418 (+0.349079),1428 (+0.237198),206 (+0.234639).
Largest regressions are IDs1647 (−0.204382),1776 (−0.177239),706 (−0.168445).
Only identifiers/deltas are exported. These failures are retained without
changing the policy. Recall10 delta is+0.000932, interval[−0.003695,+0.005469].
Candidate Recall100 remains identical per query; the reranker cannot recover
positives missing from its fixed pool.

## Actual live latency and resources

| Method | Mean ms | p50 ms | p95 ms | Sequential queries/s |
| --- | ---: | ---: | ---: | ---: |
| Hybrid | 95.544 | 93.492 | 138.517 | 10.466 |
| Always temporal | 96.581 | 94.112 | 136.729 | 10.354 |
| Fixed gate | 95.791 | 94.274 | 135.883 | 10.439 |

First-run mean postprocessing is0.001ms hybrid,1.144ms always and0.277ms
gated. Retrieval dominates the full request, so call-count reduction cannot
be interpreted as proportional end-to-end speedup. Request timings include
GPU synchronization and exclude serialization, metrics, startup and index/cache
build. These are sequential resident-index timings, not service load tests.

First-run setup costs are2081.862ms feature/date cache,288.373ms BM25 build,
135.534ms verified dense cache/index load and3981.317ms encoder startup.
Peak encoder allocated VRAM is482,469,888 bytes (~460.1MiB); PyTorch-reserved
VRAM and both runs' profiles are retained in the aggregate. This is not a
whole-process CPU/GPU memory measurement. The original corpus embedding build
is excluded. No expensive neural cross-encoder is called.

First-run gated-minus-always full-request delta is−0.790ms, paired group95%
interval[−1.244,−0.334]ms. Gated-minus-hybrid is+0.248ms, interval
[−0.235,+0.771]ms. Replay means are92.733ms hybrid,93.788ms always,
93.141ms gated; its gated-minus-always delta is−0.647ms, interval
[−1.018,−0.218]ms, and gated-minus-hybrid+0.408ms, interval
[+0.018,+0.805]ms. The gate reduces the always-scorer's small incremental
cost, while no runtime advantage over hybrid is established. Between-run
absolute timings vary; no system-load isolation or service-concurrency
claim follows from these sequential measurements.

## Verification, tracking and next boundary

Two complete collections match byte-for-byte in plan, predictions, per-query
metrics and summary. No source, weight, parser, gate or protocol change
occurred between them. The second collection checks reproducibility of the
same fixed experiment and is not independent replication on new data.

All **338 source-enabled tests passed**. New tests verify complete test
selection, whole-group preservation, rejection of held-out fitting IDs and
changed test cardinality, actual frozen split disjointness, and primary versus
secondary metric bookkeeping. Existing CPU tests cover model score parity,
gate bypass, parser semantics and official-reference metric behavior. Ruff,
format and diff checks pass. The existing SQLAlchemy deprecation warning
remains; ordinary tests perform no GPU inference or hidden downloads.

Local MLflow run `a4068517c68040d3820d02ea95d32860` is FINISHED. Its
allowlisted aggregate includes the frozen protocol, source/evidence hashes,
quality, both timing runs and identifier-only examples. Raw text, weights,
qrels, ranked IDs and per-query timing/evaluation files remain local.
[Aggregate](../experiments/results/m4_final_gate_test447_v1.json)

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.live_gate --final-test --output artifacts/m4/final_gate_test447_v1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.live_gate --final-test --output artifacts/m4/final_gate_test447_replay_v1
uv run --frozen --extra tracking --extra dense --extra routing python experiments/export_final_gate.py --run artifacts/m4/final_gate_test447_v1 --replay artifacts/m4/final_gate_test447_replay_v1 --output experiments/results/m4_final_gate_test447_v1.json --mlflow
TEMPORALPROOF_REFERENCE_TESTS=1 uv run --frozen --extra tracking --extra dense --extra routing pytest -q
uv run --frozen --extra tracking --extra dense --extra routing ruff check .
uv run --frozen --extra tracking --extra dense --extra routing ruff format --check .
git diff --check
```

Reproduction requires the pinned local source artifacts/checkpoints/cache;
use fresh output paths and preserve the original evaluation. Do not tune and
rerun altered methods while calling this same test unseen. The next research
step is an independent TEMPO availability/schema/license/split/relevance audit,
before committing to a transfer run or comparing judge-based metrics. Preserve
the inconclusive Company Policies result and hybrid reference. No product
service, generation or ChangeImpact functionality is introduced.
