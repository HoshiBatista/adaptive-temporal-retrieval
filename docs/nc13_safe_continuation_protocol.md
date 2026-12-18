# NC13 resource-only recovery after sustained diagnosis

The first NC13 continuation was explicitly interrupted after reproduced slow batches
and ~16GiB cache reservation. Its status/logs and original NC12 roots remain unchanged.
This is not a user cancellation or a failed-quality-based model change.

Use the full-block allocator pilot from nc13_allocator_protocol.md. Recovery refuses
to run unless all4096pretrained vectors are bitwise equal to the original batch64cache
and the per-batch release mode's peak reserved memory is <=4GiB.

Keep the original mathematical recipe: same weights, batch64, token budgets, FP32/eager,
TF32off, ordering, models, candidate pools, query groups, router and all three primary
contrasts. Only release unused E5 CUDA cache after completed embedding computation.
No input/model/label/threshold changes. Cache identity remains actualbatch64; allocator
policy is recorded separately as an execution-resource parameter. Do not equate exact
pilot parity with a universal model equivalence theorem or claim a unique driver cause.

New artifacts/nc13_external_safe_v1 imports validated complete history and tensor/index
caches from the interrupted continuation. Both failed origins retain all bytes and
terminal evidence. Per-batch logging/synchronization remain; stage durations include
instrumentation and cache reuse, not fresh/uninstrumented inference throughput.

The original1hour/domain cap remains. Completed-domain metrics committed separately;
pooled export only after all1101queries/1097groups and independent CPU replay. No new
automatic retry after failure. The completed independent API result stays unchanged.
Stop both supervisors and active child process groups on a user cancellation.
