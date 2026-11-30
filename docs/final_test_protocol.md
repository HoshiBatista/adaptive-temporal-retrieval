# F — Frozen final-test protocol for the R2b/R3/R4 pipeline

**Frozen 2026-11-30, before any R2b/R3/R4 artifact was evaluated on test447, and before the
R3, R4 and T1 results were known.** The protocol is the same whatever those results turn
out to be.

Config: [`configs/experiments/f1_final_test.json`](../configs/experiments/f1_final_test.json).
Runner: `python -m temporalproof.evaluation.final_test --config configs/experiments/f1_final_test.json --output-dir artifacts/final/f1_v1`.

## Data

- Company Policies test partition of the frozen split (`company_policies_v1.json`,
  SHA-256 `4aab9585…6fa7`): 447 queries in 435 groups. The runner aborts on any other size.
- Full 30,000-passage Company Policies corpus, the same corpus as all development runs.
- Prior use: test447 was opened once before, for the M4.26 fixed-gate rule over the
  original zero-shot hybrid. Only aggregate outcomes of that different method were seen.
  The final pipeline was designed on train/validation and on the R1 decomposition, which
  did not use test data.

## Frozen artifacts

The artifacts are the same as in T1, all checked by SHA-256:

- Kiwi BM25 (`kiwi_content_morphemes_number_unit_v1`, k1 1.5, b 0.75, ε 0.25);
- the R2b epoch-3 encoder (`artifacts/r2b/full_v3`);
- the R3 selected cross-encoder (`artifacts/r3/full_v1`);
- the R4 exported router and its b = 0.25 threshold (`artifacts/r4/full_v1`).

The fast path is RRF(60) of the Kiwi and fine-tuned dense top300. The deep path reranks
the fast top100. Nothing is refitted, recalibrated or re-selected.

## Order of operations

1. Build all rankings: Kiwi, zero-shot and fine-tuned dense, both hybrids, the fine-tuned
   CE rerank for all 447 queries, the zero-shot CE rerank for all 447, and the router
   scores and decisions.
2. Only then read the published qrels and compute metrics.

## Pre-registered family (nDCG@10, test447)

| ID | Contrast |
|---|---|
| F1 | fast path (fine-tuned hybrid) − zero-shot hybrid |
| F2 | fine-tuned CE rerank − fast path |
| F3 | router at b = 0.25 − random routing at the router's achieved fraction (exact expectation) |

A contrast counts as **confirmed** when its Bonferroni-adjusted interval (1 − 0.05/3 ≈
98.33%, paired group bootstrap with 2,000 draws and seed 1729, split test groups) lies
entirely above zero. Unadjusted 95% intervals, Recall@10/100, gains/regressions, the
zero-shot CE control, per-category means, version-selection pool scores and per-query deep
latency are secondary.

The M4.26 test numbers (hybrid 0.1863, rule 0.1882) are quoted for reference only. That
pipeline (whitespace BM25, top100 pools, CUDA) differs, so no paired contrast with it is
made.

## Rules

- One run. A crash may be rerun after a fix that does not affect models, rankings or
  metrics, and the fix is reported.
- Nothing changes after any test metric is observed. All three contrasts are reported
  whatever their outcome.
- The pipeline is verified with `--smoke`, which uses a 20-query validation subset and
  never reads the test partition.
- The final test runs after T1 and after the R2b-A ablations, as the last MPS job.
