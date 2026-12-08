# NC5-A — complete source-record negative exclusion

Declared before training. Development comparison on already observed validation495,
not fresh confirmation or a gold temporal/version ability test. Source-record membership
is a proxy, not verified document ancestry. No Company test447/transfer inference.

Three sequential CUDA seeds1729/1730/1731. New strict arm starts from the same pinned
E5 base,3full epochs and original internal-dev-only best-dense epoch selection
(ties earlier). All other optimizer/tokenization/batching/split settings unchanged.
No stopping, seed/model selection or alpha tuning based on validation outcomes.

Strict configuration: explicit sibling quota0, lexical negatives7, exclude_record_siblings
true, alias protection true. Exclude every document in the query's source record and
every normalized exact-text alias from mined negatives. In InfoNCE also mask those
documents/aliases when introduced by OTHER examples' positives or negatives. Keep the
example's own positive column unmasked. Existing positive/alias masks stay active.
No claim of excluding paraphrases or identifying true version chains.

Preflight before any GPU job, training labels only:
- verify pinned lexical cache/committed N1 prepare summary and baseline files/checkpoints;
- same ordered (query,positive) support for quota A0, no-quota and strict at every epoch;
- exactly7 mined negatives for all examples, same batch layout of positive examples;
- count source-record/alias exposures in explicit negatives and unmasked InfoNCE
  columns, plus effective unmasked negative counts. Strict must have zero forbidden
  exposure; own positives are excluded from the count. Changed loss denominators are
  an intentional consequence, not evidence of a pure temporal mechanism.
- If common support fails, stop before training. Do not silently drop examples or
  backfill past rank100; a new paired-training protocol would be needed.

Primary family: strict-minus-A0 hybrid nDCG10 per seed,3contrasts, group98.3333%
intervals2000bootstrap draws/seed-specific seeds. Secondary: strict-minus-no-quota
hybrid, and dense against each control, descriptive95% intervals. Same validation
groups reused across seeds; no independence or pooled population-replication claim.
Report all seeds, full schedules, selected epochs, Recall10/100/300 and regressions.

Frozen controls per seed:
- A0: artifacts/cuda_20261201/r2b_full_v1 (1729), or robustness/seed{seed}/r2b;
- no-quota: artifacts/nc_full_quota_v1/seed{seed}, verified against its committed export.
New configs: configs/experiments/nc5_record_exclusion_v1/seed{seed}.json.
Ignored queue/status/preflight/logs/checkpoints: artifacts/nc5_record_exclusion_v1.
Export aggregates only to experiments/results/nc5_record_exclusion_v1.json after3
successes. Stop on failure/source/config/input drift, retain partial output, no overwrite.

Source/protocol/configs must be committed before execution. CLI:
```
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
.venv/bin/python -u experiments/run_nc5_record_exclusion.py
```
