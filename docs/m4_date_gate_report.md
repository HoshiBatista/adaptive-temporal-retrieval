# M4.22 — Fixed explicit-policy-day gate on training cohorts

The fixed gate invokes temporal reranking for37/500 OOF queries and118/1,458
remaining-training queries. The latter cohort's gated nDCG@10 is **0.189512**,
versus hybrid **0.187935**, delta **+0.001577**, group95% interval
**[+0.000498, +0.002773]**. Train500 OOF has a smaller, inconclusive gain.

This hypothesis was motivated by M4.21 validation failure inspection.
Both cohorts already have observed outcomes. Treat these as retrospective
training diagnostics and retain that development provenance.

## Rule declared before gated scoring

Route when the frozen query parser identifies a unique explicit policy-day
target and at least one top100 candidate has an explicit start day under
the frozen document parser. Route decisions consume query text and
candidate dates. Neither model predictions nor judgments enter the rule.

No date equality threshold is imposed. A known candidate day can differ
from the query day. General as-of and employment-only questions stay on
hybrid. Absent candidate dates also keep hybrid. The full shared unlabeled
corpus supplies the cached document dates. Original parsers are pinned.

The gate is evaluated from checksum-pinned source outputs. Its plan is
saved before computing the decisions or new gated quality. No model is
fitted in this stage. Train500 uses the grouped OOF temporal predictions
from M4.19. The other training cohort uses the frozen train500 model
predictions from M4.20. Retain these different prediction modes when
reading cohort results. Bypass copies each original metric row exactly.

## Quality and routing

| Cohort | Hybrid nDCG@10 | Always temporal | Gated | Routed |
| --- | ---: | ---: | ---: | ---: |
| Train500 grouped OOF | 0.197016 | 0.198011 | 0.197779 | 37/500 (7.4%) |
| Remaining training, frozen | 0.187935 | 0.190504 | 0.189512 | 118/1458 (8.1%) |

Train500 gated-minus-hybrid delta is **+0.000763**, interval
**[−0.001432, +0.003272]**, with6 gains,6 regressions and488 unchanged.
The remaining-training comparison has25 gains,9 regressions and1424
unchanged. Candidate pools and per-query Recall100 stay intact.

Compared with always-temporal scoring, the gate loses **−0.000232**
on train500, interval **[−0.003843, +0.003460]**, and **−0.000992**
on the other cohort, interval **[−0.002537, +0.000625]**.
The quality/call-count tradeoff needs a measured runtime evaluation.

Combining the two cohorts gives a descriptive nDCG of0.191623 versus
hybrid0.190254 and155 routed queries out of1958. This combined figure
mixes OOF and frozen-model predictions and is retained as a diagnostic.
It is not a new independent confirmation cohort. Each interval resamples
source groups2,000 times at seed1729 with fixed predictions.

The route fraction represents calls to a lightweight linear pair scorer,
not neural cross-encoder calls. Document-date caching and query parsing
still incur work. This cached analysis establishes no proportional runtime
saving, p95 or service throughput improvement. Existing GPU retrieval
outputs are reused.

## Verification

Two runs match byte-for-byte in plan, route decisions, both per-query
cohort outputs and summary. Source artifact hashes and date-parser pins
are checked. Both cohorts belong to train and share no query groups.
All316 source-enabled tests passed, including gate availability conditions,
day/role requirements and the outcome-free input signature. Ruff and
diff checks pass.

Local MLflow run `bb2f5d68f2e14ff8944c6edd6751f915` contains the
summary aggregate, route fractions and scalar metrics. Per-query
evidence remains local.
[Aggregate](../experiments/results/m4_date_gate_train_v1.json)

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.date_gate --output artifacts/m4/date_gate_train_v1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.date_gate --output artifacts/m4/date_gate_train_replay_v1
TEMPORALPROOF_REFERENCE_TESTS=1 uv run --frozen --extra tracking --extra dense --extra routing pytest -q
```

Use fresh output paths. Freeze this exact rule before an explicitly labeled
development validation transfer. Since validation failures motivated it,
the next validation result will carry that provenance. Final test remains
closed, and the adaptive expensive-reranker contribution remains open.
