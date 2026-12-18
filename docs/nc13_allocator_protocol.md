# NC13 sustained allocator diagnosis

2026-12-18. The short64document pilot passed but the sustained continuation reproduced
~34s/batch and17106468864reserved bytes with <0.5GiB live allocations between batches.
That attempt was explicitly interrupted for diagnosis, not user cancellation; history
and completed chunks preserved. Allocator behavior is a hypothesis, not established root cause.

Repeat the full4096document HSM block73728:77824, sorted exactly as original encoding,
same pretrained E5, FP32/eager/TF32off, eval/inference mode, batch64/passage512. Separate
CUDA processes: native policy cap90s, empty_cache after each completed batch cap120s.
Record per-batch elapsed/allocated/reserved/peak allocated and bitwise/max-error parity
against the original complete cached block. No relevance labels, no model/input changes.
Prefix progress retained on timeout; no approximate equality presented as exact.

If the bounded release policy completes with bitwise cache parity and bounded memory,
it may be used for resource-only continuation in a fresh root. Keep original batches,
weights, tokenization, precision, candidate pools, routing policy and original primary
comparison family. Completed old tensors remain immutable and identity-validated.
Record the allocator policy and instrumentation separately in the new manifest; don't
call measured stage time uninstrumented inference throughput. No automatic new retry
on failure; full external results are published only after all domains and CPU replay.
