# R2b-A CUDA ablation results — 2026-12-01

Against a same-device one-epoch A0 control, removing sibling negatives (A1)
and all hard negatives (A3) harms the primary dense nDCG after the declared
four-comparison correction. A2 and A4 are not established harmful on that
primary criterion. No ablation replaces the frozen fast model.

All configs preserve the [pre-existing ablation protocol](r2b_ablation_protocol.md)
and change device only. Seed1729, max_epochs3 scheduler, stop_after_epoch1,
fit1868/internal-dev190 queries, validation495/462 groups, matching CUDA
hardware/settings. A0's checkpoint is byte-identical to full CUDA R2b epoch1;
its internal-dev dense nDCG is0.289376. The Mac0.2969 is a historical reference,
not a CUDA equality requirement. This study is one seed/one trained epoch.

| Arm | Dense nDCG10 | Delta vs A0 | Primary98.75% interval | Hybrid nDCG10 |
| --- | ---: | ---: | ---: | ---: |
| A0 control | 0.312824 | 0 | — | 0.321627 |
| A1 no siblings | 0.259091 | −0.053732 | [−0.072858,−0.036027] | 0.322293 |
| A2 no lexical | 0.298029 | −0.014795 | [−0.034355,+0.003347] | 0.304427 |
| A3 in-batch only | 0.282140 | −0.030684 | [−0.052390,−0.011122] | 0.280795 |
| A4 no alias protection | 0.312516 | −0.000307 | [−0.011260,+0.011025] | 0.322424 |

Intervals resample whole validation groups2000 times at seed1729. 95% and
Bonferroni98.75% intervals, per-query gain/regression counts and Recall100
are in the aggregate. A2's95% dense interval ends just below zero, but its
corrected interval includes zero: use the prespecified family correction.
Hybrid is secondary: A2/A3 have negative corrected hybrid intervals, A1/A4
include zero. Do not select hybrid as the primary after seeing these values.

A1's dense loss with little hybrid change shows lexical fusion can mask a
component regression. A3 supports the contribution of hard negatives in this
one-epoch setting. A4's near-zero effect does not establish safety of false
negatives or justify removing the alias safeguard. A2 still backfills missing
siblings from Kiwi as specified; it does not eliminate every lexical example.

The five GPU training jobs completed sequentially; no run failed or overwrote
another. Selected weight files and config/source/summary hashes are verified.
A cached re-computation of the comparisons is byte-identical to the original.
Public files contain summaries only, not text, ranked IDs or checkpoints.

Individual aggregates: [A0](../experiments/results/cuda_20261201/a0_control.json),
[A1](../experiments/results/cuda_20261201/a1_no_siblings.json),
[A2](../experiments/results/cuda_20261201/a2_no_lexical.json),
[A3](../experiments/results/cuda_20261201/a3_in_batch_only.json),
[A4](../experiments/results/cuda_20261201/a4_no_alias_protection.json).
[Comparison](../experiments/results/cuda_20261201/ablation_comparison.json) ·
[Queue manifest](../experiments/results/cuda_20261201/manifest.json).

```bash
uv run --frozen --extra dense --extra routing --extra tracking --extra korean python -m temporalproof.evaluation.r2b_ablation --runs artifacts/cuda_20261201/r2b_ablation --output /tmp/cuda-ablation-recheck.json
cmp artifacts/cuda_20261201/r2b_ablation/comparison_v1.json /tmp/cuda-ablation-recheck.json
```

Training commands/config hashes are recorded in the local queue status;
CUDA configs are committed separately from untouched MPS configs. T1/F1
were not executed. These repeated-use validation ablations explain the
training result and are not an untouched final evaluation.
