# Combined frozen evaluation — CUDA follow-up, 2026-12-01

This protocol adds arms to, and does not replace, `t1_transfer_protocol.md` and
`final_test_protocol.md`. The original v1 configs and historical Mac evidence remain
unchanged. This document and all inference/config code must be committed and pushed
**before the first new T1 domain inference**. The queue checks a clean pushed HEAD.

## Provenance and scope

Company validation495 has been repeatedly observed during development. Company
internal-dev190 has been reused for checkpoint selection and policy development.
Neither is an untouched confirmation set. The earlier M4.26 experiment already exposed
Company test447; a new F1 could only be a final frozen comparison, never a pristine
first test. **No new F1 inference is included in this queue.** If run later, F1 must
use these exact frozen main-seed checkpoints and policies without transfer-driven
selection, plus a committed compatible F1 runner/config. It is not authorized by a
queue completion note. T0 transfer audits (and documented earlier technical smoke)
are prior exposure, not evidence that these domains are entirely unseen.

No new dataset/model download, paid judge, synthetic relevance labels or relabeling.
The existing pinned archive/adapters, relevance scale, qrel nDCG and recall definitions,
Kiwi tokenizer, RRF300, E5 truncation and CE head100 remain as in v1. Each transfer
domain uses its own entire 30,000-passage corpus and all 3,000 queries. Duplicate query
and shared-passage groups use `build_groups` within each domain. Report actual group
counts; Terms of Service query duplication substantially reduces effective sample size.
License uncertainty prevents redistribution of raw benchmark text and fine-tuned weights.

## Frozen inputs and added arms

Config: `configs/experiments/cuda_20261201/t1_combined.json`; immutable input digests:
`configs/experiments/cuda_20261201/combined_frozen_inputs.json`.
Main seed1729: CUDA R2b epoch3 and R3 epoch2, reconstructed from published base models;
no claim of Mac checkpoint identity. Synthetic Version CE and its ablations are **not
adopted**, and alpha is not reselected after validation. The Company CUDA replication
of alpha0.25 is inconclusive (delta +0.0005644, 95% CI [-0.0041194,+0.0051937]).

Retain all original arms and P1–P3. Add:

- Fixed VAR-CE: R3 scores only members of label-free character-trigram Jaccard families
  (connected components, tau0.5) among the first100 candidates; families must touch
  top10 and contain at least2 members. Preserve family rank positions. Fusion is
  alpha0.25 z(CE) + 0.75 z(negative fast rank), within each family.
- Family router: unchanged19 pre-deep features, median imputation + missing indicators,
  standardization and balanced L2 logistic regression C1. Fit ONLY Company train's
  internal-dev190 using R3 VAR-minus-fast gain>1e-12 targets (17 positives). This is a
  selection-biased development fit, not OOF evidence. Portable model parameters and
  thresholds are frozen before transfer. No expensive scores/outcomes as features.
- Density rule: top10 mean pairwise trigram Jaccard. Its deployment threshold is a
  Company-internal-dev quantile. Additionally compare a **batch feature-only** top-N
  density control at exactly the number of learned-router calls, with stable query-ID
  ties. That batch control is not a deployable fixed-threshold policy and is not
  calibration on relevance outcomes. Equal calls do not imply equal pairs or GPU time.
- Random reference: expected per-query mixture at the achieved learned call fraction;
  report expected modeled extra cost separately, without stochastic lucky-run selection.

Primary budget0.25; thresholds at0.10/0.25/0.50 are frozen Company-fit quantiles. Domain
call fractions are allowed to drift. Never force learned thresholds to transfer quotas.
For each domain report P4 VAR-minus-fast, P5 learned-family-router-minus-random and
P6 learned-family-router-minus-density at matched calls. A learned advantage requires
both P5 and P6, not only P5. Keep original P1 FT-hybrid-minus-zero-shot-hybrid,
P2 full-CE-minus-fast and P3 classic-router-minus-random. Each question family uses
Bonferroni across its three domains (98.3333% group-bootstrap interval), alongside95%.
This does **not** establish global FWER control over all six questions. Secondary budget
curves, recall and pool diagnostics are exploratory. Use seed1729/2000 bootstrap draws.

All pre-deep decisions are saved before CE; all rankings are saved before metric
computation. Family scores are independently executed on the selected members;
full-head logits are not reused to fabricate reduced inference cost. Full CE, record-pool
probes and zero-shot500 controls are separate offline computations. Selective timings
computed from all-deep outcomes are modeled costs, not complete request latency.

## Ordered execution and robustness

1. Completed Company CUDA alpha0.25 replication, frozen before transfer.
2. T1 University → Terms of Service → Law, once per frozen config; no fitting or tuning
   after observing a preceding domain. Atomic domain summaries/predictions are retained
   if a later domain fails. Never silently rerun failed completed domains as a new test.
3. Analyze cached Company/transfer router outcomes with matched random and simple rule,
   plus the predeclared budget curves. No new held-out selection or inference.
4. Full R2b3epochs → R3 2epochs → fixed-alpha VAR validation for seeds1730 and1731.
   Same Company train/validation/test manifest and training procedure. Procedure seeds
   also alter internal-dev membership/mining; do not call this optimization-only seed
   variance. Main1729 alone remains the transfer model, regardless of new seed results.
   Report all3 seeds, means/sample SD/ranges, paired per-query group intervals conditional
   on each fit. Do not claim a population seed-confidence interval from three seeds.
5. Last, idle GPU complete warm request benchmark on validation495: fast, full CE,
   fixed VAR, learned family router, fixed density rule. Independent retrieval for each
   method, E5 query batch1, same resident FT E5 + CE, concurrency1, thread env1. Three
   warmups per method; rotate five method orders by sorted query ordinal. Synchronize
   CUDA around complete requests; include lexical search, embedding, dense search,
   fusion, required pre-deep features, routing, clustering and actual chosen CE calls.
   Setup/index/corpus encoding excluded and reported separately. Save predictions before
   quality metrics, verify fast-ranking parity across methods, count mismatches versus
   batch64 cached candidates, report nDCG/recall on measured rankings, p50/p95, sequential
   throughput and peak allocated/reserved CUDA memory. Not HTTP/load-test performance.

The durable queue stops on failures or source/config drift. Do not run competing GPU
jobs or CPU benchmarks concurrently. Aggregate-only exports go to
`experiments/results/cuda_followup_20261201`; raw outputs and weights stay ignored.
Run status: `artifacts/cuda_20261201/followup_queue_v1/status.json`.
