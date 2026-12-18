# NC12: execution repair and live adaptive HTTP,2026-12-18

Authorized sequential follow-ups. NC10/NC11 failed, no completed external quality
results. Preserve original roots/status/logs and failure inventory. No test447 reopening.

## External variant

Original CE only_second cannot represent some long TEMPO questions at pair384.
Use the SAME pinned tokenizer, weights,384tokens/batch64, FP32/eager CUDA, but explicit
Hugging Face longest_first truncation for BOTH zero/tuned CE arms. This can truncate
query text, including dates; no guarantee the complete question survives. Token IDs
are truncated directly without decode/re-encode. It is not unchanged NC9/NC10 or
official TEMPO reproduction. No filtering/skipping/rewriting queries or labels.

Same1101queries/1097groups, full corpora, ranks/pools/statistics and primary3contrast
family from NC9. No fitting/tuning on external outcomes. The incomplete first CE trace
was not scored against gold. New root artifacts/nc12_external_v1. Sparse recipe unchanged.
Reuse only input/weights/length/batch/output-hash-validated NC10 E5 chunks and verified
indexes. Sparse metadata copied; tensor files linked read-only. Check unchanged encoder
arithmetic against original execution commit. Report cached times as cached, not fresh
encoder throughput. No CE logits reused. Cap1hour per domain, bounded index build as NC10.
Freeze source/configs before inference; commit completed domains/pooled result separately.

## Deployment integration and HTTP measurement

Expose opt-in adaptive/margin_rule/random_route only with a validated frozen JSON
deployment. Bind exact N1-inner0 E5/CE checkpoint hashes, original corpus/split,300pool,
100head, RRF60/alpha.25, query128/passages512/CE384/batch64 and longest_first recipe.
Reuse the pre-external Company-only409query Ridge fit and training thresholds unchanged.
Reject missing/wrong checkpoints or malformed/label-bearing policy feature schemas.
No refit. Free-text query insertion is unknown; preserve candidate insertion metadata.
This differs from training's available query insertion and is an explicit input shift.

Adaptive: strict predicted gain > frozen training threshold, then global fusion100,
otherwise fast. Margin: training margin25th percentile, strict less-than. Random control:
SHA256(seed1729,query) uniform score<.25; stable across repetitions. Actual route rates
may differ; this does not establish matched milliseconds. Routing precedes any CE call;
multiple requested methods share CE work, so benchmark each method independently.

After external success and CPU verification, measure six methods fast/global_fused/var_ce/
adaptive/margin_rule/random_route over the same seeded100Company validation questions,
three untimed warmups per method, concurrency1/2,1200closed-loop HTTP requests. CUDA only,
one service, no external GPU overlap. Startup separate, no cold-cache/WAN claim. Save
wall timing, ranks/metrics/route decisions and CE pairs; actual paired bootstrap analyses
use100queries and their official grouped split, not repeated concurrency observations as
independent samples. Same-rate random expectation is offline fast+actual_rate*(deep-fast),
not an inference feature. Primary adaptive-minus-same-rate-random quality contrast;
all other method comparisons descriptive.95%group bootstrap2000draws/seed1729. No winner
selection or generalization claim from reused validation. Startup10min, workload20min cap.

CPU replay must verify raw output hashes, query coverage and aggregates before report.
Native valid-time labels remain unresolved by this experiment. Software contracts are
separate. Broad novelty and superiority to all simple policies are not presumed.

Before the external queue, one bounded runtime-only CUDA API smoke is allowed on the
first3seeded Company validation examples: six methods,18requests WITHOUT query_id,
no gold/quality calculation. Dedicated smoke root,10minute startup cap, original
deployment and same manifest. It validates actual CUDA bindings/availability/CE skipping,
does not select policies or tune thresholds, and may populate the corpus vector cache.
Full workload subsequently starts a fresh service; startup cache reuse is disclosed.

Commands (clean committed checkout, all local inputs required):

- `uv run --frozen python experiments/smoke_nc12_api.py` — one-shot runtime smoke.
- `uv run --frozen python experiments/run_nc12_external.py` — new external root,
  validated reuse of the failed attempt's caches; refuses an existing attempt unless
  explicit --resume with identical frozen execution inputs.
- `uv run --frozen python experiments/run_nc12_completion.py` — wait for external
  success, CPU replay, single API/GPU workload, report and guarded separate commits/push.
- `uv run --frozen python experiments/run_nc12_api.py --verify` — CPU trace/quality
  replay after completion, no new model inference.

Runtime status roots nc12_external_v1/nc12_completion_v1 under artifacts. The original
failed queues are terminal and stay terminal. A full stop must cancel/terminate BOTH
new supervisors plus any active child group recorded by the completion controller.
