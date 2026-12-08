# NC4-L — live frozen budget policies and feature overhead

Declared before run. Engineering/development on historically observed N1 outer408;
no new efficacy confirmation, refit, threshold tuning or best-policy selection.
No Company validation/test447 or transfer query inference. Preserve N1/FC/NC2/NC3.

1. Verify N1 plan, original committed outer summary/checkpoint/prediction hashes;
   verify NC2 fit.json against the committed NC2 result's fit SHA. Freeze full25/full50
   models and penalties; verify stored decisions from original predeep features.
   Create shuffled controls by seed1729 permutation of each saved K vector, without gold.
2. Setup only: reconstruct sparse/dense/RRF inputs using pinned original lexical cache,
   N1 outer E5 weights and original length-sorted query/corpus batch64 encoding.
   Require exact full fast-pool parity with N1; pre-deep numeric feature parity within
   absolute1e-6 (None exact), and exact full25/full50 decision parity. Abort on drift;
   preserve failed artifacts. Do not tune to force agreement.
3. Release E5 before timing. R3 resident alone; RTX5060Ti, CUDA FP32/eager/TF32off,
   max_length384, batch64, dynamic padding/only_second, CPU thread env1, concurrency1.
   Eight arms: fast0, fixed25/50/100, full25/50, shuffled25/50. Each independently runs
   only its selected K CE pairs. K0 skips CE. No shared fresh logits or shared features.
4. For learned arms, recompute existing extract_features over sparse/dense/RRF head100
   and version_features over fast top10 texts inside every timed request, then predict
   gains and select K using frozen lambda. Features depend on pre-deep inputs only;
   no gold, cached logits, outcome-derived online values or supplied saved choice.
   Controls skip feature/router work; shuffle assignments are frozen offline controls.
5. Three warmup requests per arm (first3 IDs), then two full408-query sweeps, rotating
   eight-arm order by query position and reversing in sweep2:6528 measured requests.
   Synchronize CUDA at outer timer boundaries. Include real feature extraction,
   inference/choice, passage lookup, tokenization/transfers/forward, fusion/sorting.
   Record feature/router/deep components and total. Exclude preparation of fast-stage
   inputs, model load, provenance/parity/metrics and trace I/O. This is post-fast
   incremental latency, not complete request/API performance.
6. Save trace before metric analysis. Require live choices equal frozen assignments
   (checked outside timers), exact trace coverage, finite timings and within-request
   additive timing consistency. Compare rankings/logits with cached prefix replay and
   sweep2 with sweep1; record numerical/ranking drift, never tune to remove it.
7. Report nDCG10/Recall10/100, realized pair counts/histograms, skipping fraction,
   total/feature/router/deep mean/p50/p95, per-sweep total, operations/s and peak VRAM.
   Two full-minus-seeded-shuffle contrasts: descriptive paired query-group97.5% CIs,
   seed1729/2000draws; latency paired mean differences with descriptive95% CIs.
   Shuffle matches pairs, not milliseconds. Fixed-K comparisons have different pairs.
   Conditional fixed-model reused-development evidence; no new confirmatory claims,
   no population-p95 claim, no repeated queries counted as independent quality units.
8. Source/protocol clean committed before launch and unchanged at completion.
   Save manifest, assignments, reconstructed fast inputs, trace/status ignored under
   `artifacts/nc4_adaptive_latency_v1`; refuse existing outputs. Export aggregates to
   `experiments/results/nc4_adaptive_latency_v1.json`. No downloads or retraining.

```
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
.venv/bin/python -u -m temporalproof.evaluation.adaptive_latency
```
