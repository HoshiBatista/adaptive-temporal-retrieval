# NC6-P — training-only GPU cost targets and latency-aware K pilot

Frozen before new timing/fit/evaluation. N1 historically observed development only;
no fresh confirmation, novelty or production claim. Preserve NC2/3/4/5 and FC.
No Company validation/test447/transfer query inference or reranker/encoder retraining.

1. Verify N1 plan, committed summaries, prediction hashes and R3 weights. Freeze the
   original NC2 full gain model by committed fit SHA; no gain refit/hyperparameter search.
2. Measure independent K10/25/50/100 CE+fusion on inner0..3 OOF partitions only:
   1650queries/6600timed operations, one sweep per fold, rotating four-K order.
   Three warmup calls/K/fold. Sequential resident fold-specific R3, CUDA required,
   FP32/eager/TF32off, max384/batch64/dynamic padding/only_second, CPU thread env1.
   Each query excluded from its base fit; cached corpus and candidate pools unchanged.
3. Timers include passage list assembly, tokenization/transfers/forward, fusion/sort;
   synchronize boundaries. Exclude feature/router/fast retrieval/model load/trace I/O.
   Save fresh logits/ranks/times. Cost targets are actual added seconds, not pair count.
4. Cost features accept query text and exactly100 fast passage texts only:
   query characters plus sum/max/padded character counts for each K; padded count is
   sum(batch_size*maximum_characters_in_batch), batch64. These are length proxies,
   not exact tokens/FLOPs. No gold/logits/observed reranker duration as inference input.
5. Fit StandardScaler+multioutput Ridge(alpha1) to log(seconds) for4K on inner1650.
   Export JSON/numpy parameters; exp predictions clipped log[-20,10], cumulative-max
   over increasing K to enforce nondecreasing estimated cost. K0 cost0.
   Static-cost control uses inner per-K mean durations, also cumulative-max.
6. Use original NC2 predicted gains and choose argmax(gain - lambda*estimated_seconds),
   lower-K ties. Two targets: inner measured fixed25 and fixed50 mean seconds.
   Calibrate lambda>=0 with80binary steps so INNER PREDICTED mean cost<=target;
   lambda0 if feasible. No calibration on outer durations/quality, no guarantee of
   actual budget satisfaction. Length-aware and static controls each calibrate on train.
7. Freeze/export models, lambdas, budgets, outer choices and source/input hashes BEFORE
   collecting new outer cost outcomes. Outer text/predeep/frozen candidates are allowed
   for inference; old outer outcomes are historically exposed, not new independent data.
8. Then independently measure outer408×4K=1632operations in the same process/settings,
   warmup3/K; no source/model changes. Total8232new timed GPU operations. Evaluate
   frozen length/static choices and NC2 pair policies by recombining each query's own
   freshly measured K quality/time. Also all fixedK, histogram-shuffle expectation and
   seed1729 shuffle of each learned assignment. This is measured-cost TRACE REPLAY,
   not live adaptive-policy latency; router/features/HTTP/search time are excluded.
9. Report nDCG10/Recall10/100, pairs, realized CE+fusion mean/p50/p95 and drift from
   training-derived targets, cost-prediction MAE/bias versus static means. Training
   errors are in-sample, label them; outer errors descriptive. One sweep cannot establish
   population-p95 or run-to-run uncertainty. No latency-splicing with NC3/4.
10. Two primary development contrasts: length-aware minus static-cost policy quality,
    one per target; grouped paired97.5% intervals2000draws/seed1729. Also paired mean-ms
    deltas95%, report cost differences and drift explicitly. Histograms match pairs,
    not latency; do not claim matched-latency superiority merely from quality intervals.

Raw source manifest/status/models/traces: ignored `artifacts/nc6_latency_cost_v1`;
refuse existing outputs and retain failures. Source/protocol clean committed before
execution, verify unchanged between folds and before export. Aggregate export only:
`experiments/results/nc6_latency_cost_v1.json`. No downloads.

```
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
.venv/bin/python -u -m temporalproof.evaluation.latency_cost
```
