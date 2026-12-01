# FC-P — Power of the frozen FC test447 family (written before any FC inference)

This note was written **after** the FC protocol was frozen (`0d9a035`) and **before** any FC
inference. It changes no arm, threshold or decision rule. It records in advance what
test447 can and cannot detect, so that a non-significant result is not misread as
evidence of no effect.

Method: each contrast's development 95% group-bootstrap interval gives SE = half-width /
1.96. That SE is rescaled to the 435 test groups by √(dev groups / 435). The level is the
frozen two-sided Bonferroni 1 − 0.05/3 (z = 2.394), and power is computed at 80%. This is a
normal approximation. Source: `evaluation/fc_power.py` → `experiments/results/fc_power_v1.json`.

| Contrast | Source of spread | SE on test | MDE (80% power) | Power at plausible effects |
|---|---|---:|---:|---|
| F1 fast − zero-shot hybrid | R2b validation | 0.0113 | 0.036 | ≈1.00 at +0.148 |
| F2 VAR-CE − fast | CUDA seed-1729 validation | 0.0024 | 0.0079 | 0.07 at +0.0022 (pooled transfer); 0.17 at +0.0035 (seed mean); 0.44 at +0.0055 (Mac) |
| F3 global fusion − fast | N1 procedural outer | 0.0060 | 0.019 | 0.97 at +0.025 (N1); ≈1.00 at +0.034 (internal dev) |

**Pre-stated reading:**

- **F2 is underpowered.** A VAR-CE effect as large as the pooled transfer estimate would be
  "confirmed" only about 7% of the time. A non-confirmed F2 is therefore **expected** and
  will not be reported as evidence against VAR-CE. The pooled transfer estimate
  (`var_meta_report.md`) remains the main evidence on VAR-CE. A confirmed F2 would
  suggest an effect larger than the development estimates.
- **F1 and F3 are well powered** for their development effect sizes. If F3 is not
  confirmed, that is informative: it would mean the true global-fusion gain on test is
  likely below about 0.02, smaller than the train-side estimates.
