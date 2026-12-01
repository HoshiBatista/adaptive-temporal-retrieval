# FC — Frozen final comparison on CUDA (test447 + secondary checks)

**Frozen 2026-12-01, before any FC inference.** Runner: `evaluation/final_cuda.py`;
config: `configs/experiments/cuda_20261201/final_cuda_fc.json`; launcher:
`experiments/run_final_cuda.sh`. This document and the code must be committed and pushed
before the launcher runs. The launcher refuses a dirty tree or a HEAD that is not on
`origin/main`.

## Relation to earlier protocols

- `final_test_protocol.md` (2026-11-30, Mac v1 artifacts, F1 fast / F2 full CE / F3 router)
  **was never run**. It is superseded: the combined CUDA protocol requires F1 to use the
  frozen CUDA main-seed (1729) checkpoints, and R3/R4/N1 since established that full CE
  reranking and routing do not help. Its file is kept unchanged as history.
- Company test447 was exposed once before, by M4.26 (a different method; aggregate outcomes
  only). FC is a final frozen comparison, not a pristine first test.

## Frozen artifacts and arms

- R2b: `artifacts/cuda_20261201/r2b_full_v1`, selected epoch checkpoint verified by SHA-256.
- R3: `artifacts/cuda_20261201/r3_full_v1`, selected epoch checkpoint verified by SHA-256.
- Kiwi BM25, RRF(offset and depth from the R2b summary), E5 truncation as in R2b.

| Arm | Definition |
|---|---|
| `e5_zero_shot_hybrid` | Kiwi BM25 + zero-shot E5, RRF |
| `fast` | Kiwi BM25 + fine-tuned E5 (R2b), RRF |
| `var_ce` | R3 CE inside near-duplicate families (τ 0.5) touching the top10, within-family α·z(CE)+(1−α)·z(−rank), α 0.25 |
| `global_fused` | α·z(CE)+(1−α)·z(−rank) over the whole fast head100, α 0.25 |

Both fused arms come from one R3 pass over the head100 through
`var_components.component_rankings`, the code used in the CUDA internal-dev component
study. Ranks 101+ keep fast order. α = 0.25 is inherited from VAR and is **not
re-selected**.

**Prior exposure of `global_fused`, disclosed:** internal dev 0.3537 vs fast 0.3195
(component study) and N1 procedural outer +0.025 [+0.013, +0.037]. These observations are
why the arm is included. It has never been scored on validation, transfer or test.

## Jobs

| Job | Role | Family | Decision |
|---|---|---|---|
| `transfer:university`, `transfer:terms_of_service`, `transfer:law` | secondary, pre-registered | G: `global_fused − fast` per domain, Bonferroni over 3 domains | "transfers" if the 98.33% lower bound > 0 |
| `validation` | secondary, descriptive | — | validation was observed repeatedly |
| `test` | **primary**, single use | F1 `fast − e5_zero_shot_hybrid`; F2 `var_ce − fast`; F3 `global_fused − fast`; Bonferroni over 3 | "confirmed" if the 98.33% lower bound > 0 |

The transfer jobs also report F1/F2 again. They are already known from T1 and are
reported for parity, not re-tested. The test job runs **last**. Nothing (code, config,
α, τ, depths) may change between jobs.

## Order of operations and outputs

For each job, all four rankings are written to `predictions.jsonl` before qrels are read.
Then `per_query.jsonl` and `summary.json` follow: means for nDCG@10 and Recall@10/100,
paired group bootstrap (2,000 draws, seed 1729) at 95% and at 98.33%, gains/regressions
and descriptive per-category slices. Company groups come from the frozen split, and
transfer groups from `splits.build_groups`.

## Rules

- One run per job. A crash may be rerun into a new directory after a fix that changes no
  ranking, metric or model. The fix is reported.
- All outcomes are reported, including negative ones. No arm, α or job is dropped or added
  after any FC metric is observed.
- `test` requires `--confirm-single-use` and is refused in smoke mode. Smoke runs use a
  validation subset only.

## Expected cost (RTX 5060 Ti)

About 5 min for test447, about 5 min for validation, and about 10–12 min per transfer
domain. The total is under 1 h.
