# NC11 — ordered completion,2026-12-18

User authorized these steps in order, preserving commits at meaningful points.
1. Await terminal NC10; verify completed external domains from ranks/logits/gold,
   paired aggregates and frozen source. Incomplete runs remain incomplete.
2. Then start ONE local API/GPU process, no overlap with external inference. Benchmark
   actual shipped fast/global_fused/var_ce methods. Adaptive HTTP method is not shipped;
   do not label static timings as learned-policy latency. Report that integration gap.
   Existing Company validation only, fixed first100 from seeded API examples, no test447.
   Each method:3untimed warmups;100closed-loop requests at concurrency1and2. Client wall
   latency includes HTTP/JSON and server-lock waiting. Methods tested separately, order
   fast/global_fused/var_ce fixed. Startup measured separately; no cold-cache claim.
   R2b/R3 CUDA full_v1 assets, original hashes, no training or quality selection. Fail on
   missing methods/degraded lexical-only deployment, HTTP errors or identity mismatch.
   Max10min startup,20min measurement. End server afterwards.600requests total.
   Request traces ignored; aggregate p50/p95/throughput and errors/public identities only.
3. Historical applicability: retain the published-label gap and software-only evidence;
   no manufactured relevance judgments. Audit acceptable candidate provenance before
   making any benchmark claim. Missing native labels remain an explicit research limit.
4. Consolidate a claim/evidence/status table and preserve all negative/inconclusive results.
5. Add actual runnable reproduction commands and defense acceptance checklist. No new
   full-corpus run/model training/FC rescoring triggered by documentation commands.

Source freeze for NC10 remains until terminal status. New experiment files/docs only
are prepared meanwhile. Successful verification, API measurement and final handoff
are separate commits; no mixing unrelated staged files or automatic force pushes.

Controller: `uv run --frozen python experiments/run_nc11_completion.py`, from a clean
committed checkout, creates `artifacts/nc11_completion_v1` once. Wait cap4hours;
verification cap10minutes; combined API startup+measurement hard cap30minutes.
Another compute process on GPU blocks the API benchmark. Input/core hashes are checked
between stages. `cancel` in that directory or SIGTERM cancels the controller and its
active process group (including the API server). A user-stopped NC10 never starts API
automatically. Verification failure blocks later work; no silent retries/overwrite.
The original NC10 supervisor is a separate process group: a full user stop must stop
that group too. Cancelling this controller alone does not stop the original GPU run.
For this authorized completion use explicit `--continue-timeout-once`: ONLY an initial
NC10 `TimeoutExpired` permits one recorded `run_nc10_external.py --resume` continuation
with identical inputs and validated cached chunks. Existing per-domain1hour caps stay
unchanged. The continuation has a3hour5minute global cap; another failure blocks API.
No quality-based restart or modification of models, scoring or frozen source is allowed.
Successful outputs receive separate local commits. After verified report/matrix/status,
remote publication checks the original destination, branch, clean tree, commit ancestry
and exact result/document allowlist; unrelated changes block push and preserve local
commits. Read status.json and stage logs before reporting completion. API profiles at
readiness identify actual CUDA models and their hashes; startup allocation is not
reported as measured request peak VRAM. Domain results remain descriptive until pooled
comparisons are verified. No adaptive-router superiority is inferred from static timings.

After completion CPU-only HTTP replay:
`uv run --frozen python experiments/run_nc11_api.py --verify`. It checks all600request
IDs, six trace hashes, quantiles, CE-pair means and throughput arithmetic using recorded
batch wall time. This verifies saved measurements, not a second independent load run.
HTTP request timeout30seconds bounds an in-flight call at the measurement deadline.
