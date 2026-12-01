# CUDA procedure-seed robustness on Company validation

Main1729 and additional1730/1731 each follow R2b3epochs → R3 2epochs → frozen VARalpha0.25.
Epochs are selected on that seed's internal-dev, never on validation/transfer/test.
No best-seed replacement of the frozen1729 transfer model. All495 validation queries.

| Seed | FT hybrid nDCG@10 | VAR nDCG@10 | VAR-minus-fast | Conditional paired group95% CI |
|---|---:|---:|---:|---|
| 1729 | 0.345107 | 0.345671 | +0.000564 | [-0.004119,+0.005194] |
| 1730 | 0.346014 | 0.350674 | +0.004660 | [-0.000855,+0.010269] |
| 1731 | 0.319874 | 0.325187 | +0.005313 | [+0.000244,+0.010668] |

| Method | Mean | Sample SD | Min | Max |
|---|---:|---:|---:|---:|
| fast | 0.336998 | 0.014837 | 0.319874 | 0.346014 |
| var_ce | 0.340511 | 0.013505 | 0.325187 | 0.350674 |

VAR has a positive point delta for each seed, but only1731 has a positive conditional95%
lower bound. These intervals are descriptive and unadjusted across the three seeds.
The broad fast-score spread0.3199–0.3460 is material: one successful seed does not prove
stable improvement. The shared validation set makes the three observations dependent.
These are **procedure seeds**: they alter internal-dev membership, negative mining and
optimization. This is not an isolated optimization-seed variance study. Three seeds
support descriptive mean/SD/range, not a population-confidence claim over possible fits.

Evidence: `experiments/results/cuda_followup_20261201/robustness_analysis.json` and all
per-seed R2b/R3/VAR exports. Epoch weights remain ignored locally; their hashes and
cross-stage dependencies passed `experiments/verify_cuda_followup.py`.
