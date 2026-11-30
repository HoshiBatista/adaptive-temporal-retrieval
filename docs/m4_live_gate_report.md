# M4.25 — Frozen comparison protocol and live GPU train smoke

The fixed gate's postprocessing saving is small relative to live retrieval.
Across100 known training queries, full request means are **91.339 ms hybrid**,
**92.419 ms always-temporal**, and **91.923 ms gated**. The gate invokes the
linear model9 times. Its nDCG@10 is **0.159394** versus hybrid **0.162288**;
quality is lower on this deterministic subset. Retain this negative result.

The final-comparison protocol is now frozen in
[JSON](../experiments/configs/m4_fixed_gate_final_v1.json) and
[the protocol document](m4_final_comparison_protocol.md), SHA256
`758f3fe4cdd58639b1b5d411df360b039ee0569bac11f0abeabe2876e1ff156b`.
No final-test outcomes were evaluated. The live smoke verifies execution and
reproducibility on previously observed training outcomes.

## Collection

Select100 remaining-training groups by SHA256("M4.25:" + group_id), including
all their queries (100 in this selection), without reading quality outcomes.
They exclude the frozen model's fitting groups. Corpus, retrieval depths100,
RRF offset60, BM25 parameters, E5 revision/tokenization/pooling, date parsers,
feature code and M4.20 temporal state match the pinned specification.

For every query independently rerun GPU E5 query encoding, FAISS dense search,
BM25 and RRF for hybrid, always-temporal and gated-temporal. Rotate the three
methods' execution order across queries. Collect ranks/timings, save predictions,
then compare with M4.20 ranks and compute published-ID qrel metrics. Original
hybrid and always-temporal rankings match M4.20 exactly. All three modes have
identical top100 candidate sets. Closed gates skip pair-feature/model scoring.

Concurrency is1, OMP/MKL/OpenBLAS threads1, with3 warmup queries per method.
Query embedding executes on RTX5060Ti; FAISS/BM25 and the small linear scorer
run on CPU. No model downloads, fitting or new corpus embedding build occurs.
The gate remains validation-motivated. The smoke is not independent confirmation.

## Quality

| Method | nDCG@10 |
| --- | ---: |
| Hybrid | 0.162288 |
| Always temporal | 0.164582 |
| Fixed gate | 0.159394 |

Gated-minus-hybrid delta is **−0.002894**, paired group95% interval
**[−0.007954, +0.000670]**. Gated-minus-always delta is **−0.005188**, interval
**[−0.011991, +0.000370]**. Intervals use seed1729 and2000 group draws.
Against hybrid,1 query improves,2 regress and97 stay unchanged. IDs78
(−0.149655) and1031 (−0.173197) regress; ID1152 improves (+0.033501).
This narrow subset contains only9 model calls. Do not extrapolate its mean
to the complete remaining-train cohort or treat it as an independent quality
test. All Recall100 values retain candidate parity. The complete aggregate
also includes Recall10/20 and reference-prefix nDCG.

## Full-request timing

| Method | Mean ms | p50 ms | p95 ms | Sequential queries/s |
| --- | ---: | ---: | ---: | ---: |
| Hybrid | 91.339 | 89.911 | 125.896 | 10.948 |
| Always temporal | 92.419 | 89.931 | 130.881 | 10.820 |
| Fixed gate | 91.923 | 88.687 | 129.791 | 10.879 |

Postprocessing means are0.001ms hybrid,1.137ms always and0.271ms gated.
Gated-minus-always postprocessing delta is **−0.866ms**, group interval
[−0.922,−0.800]ms. The full-request delta is **−0.495ms**, interval
[−1.098,+0.170]ms. Full-request gated-minus-hybrid is+0.585ms,
interval[−0.038,+1.291]ms. Retrieval dominates this execution path.

Replay full-request means are91.938ms hybrid,92.488ms always and91.836ms
gated. Replay gated-minus-always is−0.652ms, interval[−1.172,−0.102]ms;
gated-minus-hybrid is−0.101ms, interval[−0.964,+0.583]ms. Both runs' raw
aggregate timing and paired group intervals are retained. There is no
established runtime advantage over hybrid or a large full-request speedup.
Intervals describe this local sequential query sample, without system-load
isolation or concurrent service testing.

First-run setup, excluded from request timing: BM25 build292.934ms,
verified cache load/dense index251.841ms, feature/date cache2144.130ms,
encoder startup6977.966ms. Original corpus embedding build is excluded.
Peak encoder allocated VRAM is482,416,640 bytes (~460.1MiB), reserved
509,607,936 bytes (486MiB). These PyTorch values do not measure whole-process
memory. Serialization, metric evaluation and startup also stay outside request
timings. Cached-index resident retrieval is not cold-start latency.

## Verification and handoff

Two runs match byte-for-byte in plan, predictions, per-query metrics and
summary. All **333 source-enabled tests passed**, including protocol-tamper
rejection, inference pins, whole-group selection, balanced method order and
timing arithmetic. Ruff/format/diff checks pass. The existing MLflow SQLAlchemy
deprecation warning remains. Local MLflow run
`faa591d8255f4720a4a1e6cde5d1486c` is FINISHED and logs the metadata aggregate
only. Per-query ranks, timing evidence and benchmark text stay local.
[Aggregate](../experiments/results/m4_live_gate_train100groups_v1.json)

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.live_gate --output artifacts/m4/live_gate_train100groups_v1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.live_gate --output artifacts/m4/live_gate_train100groups_replay_v1
uv run --frozen --extra tracking --extra dense --extra routing python experiments/export_live_gate.py --run artifacts/m4/live_gate_train100groups_v1 --replay artifacts/m4/live_gate_train100groups_replay_v1 --output experiments/results/m4_live_gate_train100groups_v1.json --mlflow
TEMPORALPROOF_REFERENCE_TESTS=1 uv run --frozen --extra tracking --extra dense --extra routing pytest -q
uv run --frozen --extra tracking --extra dense --extra routing ruff check .
uv run --frozen --extra tracking --extra dense --extra routing ruff format --check .
git diff --check
```

Use fresh output paths and the pinned local checkpoints/cache/source artifacts.
Next implement collection for all447 test queries under this exact protocol,
with fitting-group separation and predictions saved before metrics. Preserve
all outcomes and perform no post-test tuning. At M4.25 the CLI was a train smoke collector; M4.26 adds an explicit
final-test flag without changing inference. See the [final-test report](m4_final_gate_test_report.md). The adaptive expensive-reranker contribution remains
unestablished; this frozen comparison concerns a cheap temporal scorer.
