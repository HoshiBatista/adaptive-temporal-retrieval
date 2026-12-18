# NC13 external continuation — unchanged numerical recipe

Execution amendment2026-12-18 to [NC13](nc13_protocol.md), after bounded runtime pilot
and independent API measurement. Preserve original protocol bytes used by that workload.

The pilot's64selected documents produced bitwise identical cached embeddings at
batch16/32/64; batch64 peak PyTorch allocation2.182GiB. It did not reproduce or explain
the previous stall. Keep original batch64,512passage/128query tokens, FP32/eager/TF32off,
same models, tokenizer, input ordering and all predeclared NC12 ranking/statistic rules.
No refit or selection by external/validation scores. Original three pooled contrasts,
1101queries/1097groups and2000draw/1729/Bonferroni98.3333% intervals are unchanged.

New root artifacts/nc13_external_resume_v1 reuses hash-verified completed history and
validated NC12 sparse/E5 caches. Failed roots/status/logs stay immutable. History has
already been observed and is reused unchanged; this is continuation of the frozen
study, not a new unseen benchmark. No partial domain enters pooled estimates.

Pure instrumentation logs each real E5 batch start, tokenized tensor shape and elapsed
times, synchronized completion and allocated/reserved memory. It does not change model
inputs/outputs or batch sizes. Stage wall times include this logging/synchronization and
cache reuse; they are not cold-model throughput measurements. No forced cache flush,
mixed precision, raw-text truncation or changed candidate pools are introduced.

Keep1hour/domain cap. New completion supervisor performs CPU replay only after all
domains finish; the independently completed1200request API workload is never rerun by
that supervisor. No automatic retry on new failures. On stop terminate BOTH supervisors
and any active child groups; preserve partial blocks and report terminal state.
