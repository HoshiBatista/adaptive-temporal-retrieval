# M4.23 — Fixed date gate on development validation495

The frozen M4.22 rule routes **41/495 queries (8.28%)**. Gated nDCG@10 is
**0.200023**, versus hybrid **0.198972** and always-temporal **0.196970**.
The paired gated-minus-hybrid delta is **+0.001051**, group-bootstrap 95%
interval **[−0.000672, +0.003185]**. A hybrid advantage remains unestablished.

The rule was motivated by M4.21 validation failures. This is development
transfer on that same validation partition. Its bootstrap intervals describe
fixed predictions and do not correct for hypothesis selection. No weights,
thresholds or date parsers were fitted or changed. Final test stays closed.

## Frozen inputs and inference

The evaluator verifies the original validation pool manifest, archive/split,
canonical train500 fitting IDs, M4.20 model/fit-plan hashes and date-extractor
pins. It uses the full shared unlabeled 30,000-passage corpus for cached
features. The gate is the exact M4.22 function: explicit policy day in the
query AND at least one known candidate rule-start day. Dates need not match.

The plan and gate-module hash are saved before predictions. Closed gates
return the original hybrid hits and skip pair-feature construction and model
scoring. Open gates use the same six-feature frozen linear model as M4.21.
Neither current judgments nor realized model outcomes enter route decisions.
The always path matches M4.21's temporal ranks exactly on every query.
Predictions are saved before opening previous predictions or evaluating qrels.

## Quality and regressions

| Method | nDCG@10 | Recall@10 | Recall@20 | Recall@100 |
| --- | ---: | ---: | ---: | ---: |
| Hybrid | 0.198972 | 0.242088 | 0.292929 | 0.417744 |
| Always temporal | 0.196970 | 0.237542 | 0.287374 | 0.417744 |
| Fixed gate | 0.200023 | 0.241414 | 0.289226 | 0.417744 |

Gated-minus-always nDCG delta is **+0.003053**, interval
**[+0.000789, +0.005485]**. Against hybrid, six queries improve, seven
regress and 482 are unchanged. Largest gated regressions include IDs 972
(−0.141267), 2044 (−0.080279) and 709 (−0.053098). Largest gains include
2571 (+0.329900), 701 (+0.306574) and 5 (+0.114540).
Recall@10 delta versus hybrid is −0.000673, interval [−0.002079, 0.000000].
Candidate pools and each query's Recall@100 remain unchanged. Intervals
resample 462 query groups 2,000 times with seed 1729. Published ID judgments
remain incomplete; unjudged candidates are not established irrelevant.

## Measured incremental CPU work

| Callback | Mean ms | p50 ms | p95 ms | Sequential callbacks/s |
| --- | ---: | ---: | ---: | ---: |
| Always temporal | 0.879 | 0.872 | 1.040 | 1137.8 |
| Fixed gate | 0.146 | 0.070 | 0.948 | 6829.0 |

These are actual callback measurements at concurrency 1 with three warmups,
alternating always/gated callback order and OMP/MKL/OpenBLAS thread counts 1.
The callback includes query parsing, gate checking, and features/scoring when
invoked. Cache preparation took 2.122 seconds, including 1.322 seconds of
date extraction, and is reported separately. Timings exclude retrieval,
I/O and cache preparation. The callbacks use a small CPU linear scorer;
this is not cross-encoder latency or end-to-end service throughput. Existing
GPU-generated retrieval pools are reused without new GPU inference.

Replay means are 0.896 ms always and 0.147 ms gated; p95 values are 1.084
and 0.952 ms. Replay shared the host with unit tests, and host load was not
isolated. These two runs establish local callback timing only.

## Reproduction and tracking

Two independent runs have byte-identical plan, predictions, per-query
metrics and summary. All **319 source-enabled tests passed**; new tests
verify scorer bypass, the fixed routing condition and deterministic ties.
Ruff checks, formatting and diff checks pass. The existing MLflow/SQLAlchemy
deprecation warning remains. Local MLflow run
`f4aec2e4421746139d661fbbc0568158` is FINISHED and contains aggregate
metadata only. Raw text, model states and per-query outputs remain local.

[Aggregate](../experiments/results/m4_date_gate_validation495_v1.json)

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.gated_validation --output artifacts/m4/date_gate_validation495_v1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.gated_validation --output artifacts/m4/date_gate_validation495_replay_v1
uv run --frozen --extra tracking --extra dense --extra routing python experiments/export_gated_validation.py --run artifacts/m4/date_gate_validation495_v1 --replay artifacts/m4/date_gate_validation495_replay_v1 --output experiments/results/m4_date_gate_validation495_v1.json --mlflow
TEMPORALPROOF_REFERENCE_TESTS=1 uv run --frozen --extra tracking --extra dense --extra routing pytest -q
uv run --frozen --extra tracking --extra dense --extra routing ruff check .
uv run --frozen --extra tracking --extra dense --extra routing ruff format --check .
git diff --check
```

Use fresh output/aggregate paths. Reproduction requires the checksum-pinned
local source artifacts described above. Next, freeze a final comparison
protocol and examine train-group robustness of this exact gate before any
single final-test evaluation. Hybrid remains the reference; the thesis's
adaptive expensive-reranker contribution is still unestablished.
