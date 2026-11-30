# M4.21 — Frozen pair models on development validation495

The M4.20 temporal model scored nDCG@10 **0.196970**, compared with hybrid
**0.198972**, on495 development validation queries in462 groups. The paired
delta **−0.002002** had a95% interval **[−0.005049, +0.001034]**.
The prior positive remaining-train confirmation did not carry over as an
established advantage on this validation set. Hybrid remains the reference.

## Frozen protocol

Use exactly the two saved scaled linear models from M4.20. Their combined
state hash is
`3558945aaf7b70019779187b93ed4ca8c85ad07d34468f2256c60e10a0511110`.
Their fitting plan hash is
`ff5f328c234ded9690bfc70cedae8a2ea0bb0f13c5633321079383982b0b1915`.
Fitting IDs are checked against canonical train500. There is no fitting,
threshold selection or calibration on validation.

The existing validation495 source collection is pinned at manifest
`9d89e4079b6744f87001023c12df13073dd08550a9ace13037d34e84bb463892`.
Retain its original hybrid top100 IDs, scores and doc-ID tie behavior.
The shared full-corpus date extraction policy and parser hashes follow
M4.19–M4.20. The scorer restores scaler means/scales and logistic
coefficients directly from the frozen states. CPU inference is checked
against independent sklearn transform/inference on a synthetic fixture.

All predictions exist before metric evaluation. Published qrels are
checked against the original archive and baseline metrics are replayed
for all495 queries. Both learned rankings preserve every candidate pool
and per-query Recall100. This stage reuses existing GPU-generated pools.

## Results

| Metric | Hybrid | Non-temporal model | Temporal model |
| --- | ---: | ---: | ---: |
| nDCG@10 | 0.198972 | 0.196142 | 0.196970 |
| Recall@10 | 0.242088 | 0.239226 | 0.237542 |
| Recall@20 | 0.292929 | 0.291077 | 0.287374 |
| Recall@100 | 0.417744 | 0.417744 | 0.417744 |

Non-temporal minus hybrid nDCG is **−0.002830**, interval
**[−0.005406, −0.000463]**. Temporal minus non-temporal is **+0.000828**,
interval **[−0.001062, +0.003013]**. The temporal model improves22 queries,
regresses33 and leaves440 unchanged against hybrid.

Temporal Recall@10 delta is **−0.004545**, interval
**[−0.009185, −0.000176]**. Recall@20 delta is **−0.005556**, interval
**[−0.013641, +0.002193]**. All intervals use2,000 paired source-group
resamples, seed1729, conditional on frozen predictions.

Three largest nDCG regressions are queries565,2733 and1109. None has an
eligible explicit policy-day target under the frozen query parser.
Their positive-rank movements include9→12 and10→11,1→2, and5→11.
The generic lexical/retrieval coefficients can alter order even when
temporal indicators are unavailable.

Largest gains are2571,701 and2077. The first two have eligible policy
days, with positive-rank movements9→2 and3→1. Query701 also moves
another positive18→26. Query2077 lacks an eligible policy day and
moves one positive12→10. These selected examples illustrate mixed
effects without creating new applicability or relevance judgments.

The validation set has been used by earlier experiments, including its
initial100-query subset. Prior method development was motivated by
development failures. Keep this result as development evidence together
with the positive M4.20 confirmation. Residual semantic-family leakage,
shared corpus and incomplete judgments remain limitations.

## Cost and verification

Feature construction plus both frozen scorers averaged0.969 ms/query,
p50 0.954 ms and p95 1.127 ms in the first run. Building the full date
cache took1.368 seconds. Query and document lexical-set caches are
prepared outside the callback timer. Retrieval, file I/O and metrics
are also excluded. Each run is sequential, while the two replay jobs
shared the host concurrently. These timings are observational CPU
callback measurements, with no live service or isolated method-cost claim.

Two runs have byte-identical plans, predictions, per-query metrics and
summaries. Timing files remain separate. All314 source-enabled tests
passed, including malformed model-state rejection and fitting-ID guards.
Ruff and diff checks pass. Local MLflow run
`5edf51bb76694a9ea3464f1e4600cdec` holds the metadata aggregate
and scalar metrics. Raw predictions stay local.
[Aggregate](../experiments/results/m4_pair_frozen_validation495_v1.json)

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.frozen_validation --output artifacts/m4/pair_frozen_validation495_v1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.frozen_validation --output artifacts/m4/pair_frozen_validation495_replay_v1
TEMPORALPROOF_REFERENCE_TESTS=1 uv run --frozen --extra tracking --extra dense --extra routing pytest -q
```

Use fresh output paths. A next training-only experiment can predeclare
a conservative gate that invokes the frozen temporal scorer only when
an explicit policy day and a comparable candidate date are present.
Evaluate its quality and coverage on training groups before further
validation access. This hypothesis is motivated by the validation
failure inspection and must keep that provenance. Final test stays closed.
