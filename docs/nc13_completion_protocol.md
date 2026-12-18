# NC13 completion: independent stages and guarded publication

Wait for artifacts/nc13_external_safe_v1 terminal status with a three-hour cap.
No retries. User cancellation stops the queue, including subsequent GPU work.
Keep the recorded source digest, frozen experiment helpers, model/input hashes and
the committed long-query selection unchanged. One GPU worker at a time.

1. CPU replay of every completed external domain; aggregate/three-contrast family
   only when all domains finish. Failed external status stays failed and partial
   domain means are never promoted to pooled success. Ten-minute verification cap.
2. After GPU-idle check, run the separately preregistered history32query diagnostic
   even after an external resource failure. Ten-minute GPU cap; replay stored logits,
   ranks, metrics, short-control parity and grouped interval on CPU, five-minute cap.
   A failed verifier or source drift blocks later stages. No automatic retry.
3. Generate an evidence report from the CPU-verified external/API/diagnostic exports.
   Do not rerun the already completed1200request API workload. Update factual status
   and evidence matrix. Retain negative results, historical validation exposure and
   the unresolved native document-valid-time data gate.
4. Commit verification, diagnostic and report as separate meaningful commits.
   Push only on main, clean working tree, unchanged remote destination, descendant
   history without merges and an exact publication-path allowlist. On guard failure
   preserve local results and report blocked publication. Never force-push.

Cancellation: create artifacts/nc13_safe_completion_v1/cancel, stop both supervisors
and their active child process groups. Status files/PIDs live under their own roots.
All raw text, weights, vectors and detailed traces remain outside Git.
