# VAR-M — Post-hoc pooled evidence for VAR-CE across three transfer domains

**The pooled estimate is small and positive under the stated assumptions.** In three transfer domains
(the frozen seed-1729 model, T1), pooling the pre-registered P4 contrasts gives a
fixed-effect gain of **+0.0022 nDCG@10, 95% CI [+0.0012, +0.0031]** (two-sided p ≈ 7·10⁻⁶).
Random effects give the same value, and heterogeneity is negligible (Q = 2.02, I² ≈ 1%).
Across changed queries, 284 improve and 148 regress. Relative to the fast path the gain is
about 1%. University and Law have positive corrected intervals individually; ToS is inconclusive.
The three domains share a generation mechanism; pooling assumes independent domain estimates.

| Domain (T1, frozen seed 1729) | VAR − fast | 95% group interval | Gains / regressions |
|---|---:|---|---:|
| University | +0.0029 | [+0.0013, +0.0045] | 84 / 35 |
| Terms of Service | +0.0009 | [−0.0017, +0.0029] | 103 / 60 |
| Law | +0.0021 | [+0.0007, +0.0034] | 97 / 53 |
| **Pooled (fixed = random)** | **+0.0022** | **[+0.0012, +0.0031]** | 284 / 148 |

Company validation procedure seeds (descriptive only, all on the same 495 queries):

| Seed | Fast | VAR | Δ | 95% interval |
|---|---:|---:|---:|---|
| 1729 | 0.3451 | 0.3457 | +0.0006 | [−0.0041, +0.0052] |
| 1730 | 0.3460 | 0.3507 | +0.0047 | [−0.0009, +0.0103] |
| 1731 | 0.3199 | 0.3252 | +0.0053 | [+0.0002, +0.0107] |

All three seed deltas are positive (mean +0.0035), but the seeds share the validation
queries and are not pooled as independent evidence. The earlier Mac MPS run (+0.0055
[+0.0011, +0.0099]) is a separately trained model on the same validation set and is
likewise not pooled.

## Method and caveats

- Inputs are the committed aggregates `experiments/results/cuda_followup_20261201/transfer.json`
  and `seed{1729,1730,1731}_var_ce.json` (SHA-256 recorded). There is no new inference.
- Each domain's standard error is approximated as the 95% percentile group-bootstrap
  half-width / 1.96. Pooled intervals are normal approximations. DerSimonian–Laird τ² is ≈ 0.
- This is a **post hoc summary** of contrasts that were each pre-registered. The pooling
  itself was not pre-registered. The changed-query sign test ignores within-domain grouping
  and is descriptive only.
- The size of the effect is the point: VAR-CE has a positive but marginal pooled estimate relative to
  the fast path, not the source of the project's main gain (R2b fine-tuning, +0.03…+0.15).

Reproduce: `uv run --frozen python -m temporalproof.evaluation.var_meta --output <new.json>`.
