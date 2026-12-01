# VCE-A1 — Matched-support negative-policy results

On the fixed internal-dev endpoint, date-only training is worse than a
real-sibling control: delta **−0.004675**, declared Bonferroni98.3333% interval
**[−0.010762,−0.000187]**. Duration-only and mixed contrasts include zero at
that corrected level. No synthetic arm establishes an improvement. None is
adopted, and the original frozen R3 remains the control for further VAR work.

This is a repeated-use training-development ablation, not independent
validation or a general claim that synthetic temporal training always hurts.
The [pre-training protocol](vce_negative_ablation_protocol.md) fixes the
primary family, role rules and budget. It is not replaced after observing
secondary metrics or the supplemental Monte Carlo check.

## Matched inputs and training

Common support is1318 published positive pairs from717 fit queries, excluding
all190 internal-dev queries and every validation/test query. Each positive
supports three distinct real siblings, three single-calendar-component edits
and three single-duration-value edits. Source calendars remain valid; bare
unknown-year days and percentages are not treated as durations. The generator
is a conservative lexical rule, not independently validated semantic role gold.
Each synthetic text is excluded if it equals any normalized real-corpus text.

These are weak negative assumptions: an altered number can remain relevant to
a query. Corpus absence or a date edit is not proof of temporal incorrectness.
No benchmark labels or original data are changed. All four policies use the
same ordered positives, batch ordering,4 passages/group and83 optimizer steps
for one epoch from the same verified CUDA R3 epoch2 state. No model is selected
using evaluation quality. Per-arm training took55.7,52.2,52.0 and52.9 seconds.

| Arm | Real negatives used | Synthetic negatives used |
| --- | ---: | ---: |
| real_only | 3954 | 0 |
| date_only | 0 | 3954 |
| duration_only | 0 | 3954 |
| mixed | 1318 | 2636 |

This support/width differs from legacy VCE's4263 groups/width8. Comparisons
inside the matched study isolate the procedural negative policy; they do not
by themselves establish why the earlier, differently supported run failed.

## Internal-dev quality

Evaluation uses the same190 train-development queries/184 groups, frozen R2b
candidate lists and tau0.5/depth100/touch10/min-size2 families. All arms retain
the fixed alphas0.25/1.0; each arm's predictions precede its qrel evaluation.
No validation, test or transfer inference occurs.

| Arm | VAR nDCG10 alpha0.25 | Primary delta vs real | Corrected98.3333% interval | Pool nDCG10 |
| --- | ---: | ---: | ---: | ---: |
| real_only | 0.325928 | — | — | 0.795541 |
| date_only | 0.321253 | −0.004675 | [−0.010762,−0.000187] | 0.778255 |
| duration_only | 0.319012 | −0.006916 | [−0.020623,+0.002573] | 0.720412 |
| mixed | 0.324629 | −0.001299 | [−0.003491,+0.000154] | 0.785809 |

The original R3 alpha0.25 score is0.329777, above every additional-training
arm's point estimate. That control comparison is descriptive; the primary
family is the three matched contrasts above. The real-only arm is not promoted
as a new model from a higher record-pool score. Pool performance is not the
retrieval endpoint.

Recall10 at alpha0.25 is0.397982 for real/date/mixed and0.392719 for duration.
Recall100 remains0.609035 for every arm since the top100 candidate set is fixed.
The aggregate includes pure-CE alpha1.0, pool success1 and all95%/corrected
intervals. Duration-only has a negative pool nDCG contrast, but that secondary
finding does not turn its inconclusive primary retrieval interval into success.
Mixed has a negative95% primary interval but not the corrected interval;
retain the prespecified three-comparison correction.

## Bootstrap sensitivity and limitations

Primary intervals use2000 grouped bootstrap draws, seed1729. Because the
date-only upper bound is near zero, an explicitly post-hoc check repeated all
three primary intervals with20000 draws and the same correction:

| Arm | Additional20000-draw interval |
| --- | ---: |
| date_only | [−0.010442,−0.000248] |
| duration_only | [−0.020538,+0.002488] |
| mixed | [−0.003623,+0.000111] |

The decisions are unchanged. This checks Monte Carlo resolution, not new
training seeds or independent replication. The declared2000-draw result stays
primary. One seed, common-support selection, weak negative labels, repeated
internal-dev use and incomplete relevance judgments limit generalization.
The study does not justify removing temporal features or alias safeguards.

## Verified artifacts and reproduction

All four checkpoints were saved and checksum-verified, along with identical
evaluation IDs and per-arm negative budgets. Config SHA256 is
`d7be259d733ce697c8c67ea425baf3af7bef90a9b1d4ecc3d4e9420d792abb92`;
source/candidate/control/support hashes and resource profiles are in the
[aggregate](../experiments/results/vce_negative_ablation_cuda_v1.json).
[Supplemental resampling](../experiments/results/vce_negative_ablation_bootstrap_sensitivity_v1.json)
is stored separately and explicitly labeled post-hoc. All model weights,
synthetic text, logits/ranks and per-query evidence remain ignored/local.

All **477 source-enabled tests passed**, with1 optional Rust skip and the
existing SQLAlchemy warning. New CPU tests verify calendar validity, edit-role
separation, unknown/invalid date abstention, percent preservation, alias
exclusion and identical group support/width. Ruff/format/diff checks pass.
Local MLflow run `b0c30bec7f0d4a459042653916286c45` is FINISHED and contains
only the main aggregate and separate resampling supplement.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
uv run --frozen --extra dense --extra routing --extra tracking --extra korean python -m temporalproof.evaluation.vce_negative_ablation --output artifacts/cuda_20261201/vce_negative_ablation_v1
uv run --frozen --extra dense --extra routing --extra tracking --extra korean python experiments/export_vce_negative_ablation.py --run artifacts/cuda_20261201/vce_negative_ablation_v1 --output experiments/results/vce_negative_ablation_cuda_v1.json --mlflow
uv run --frozen --extra dense --extra routing --extra tracking --extra korean python experiments/check_vce_ablation_bootstrap.py --run artifacts/cuda_20261201/vce_negative_ablation_v1 --output experiments/results/vce_negative_ablation_bootstrap_sensitivity_v1.json
TEMPORALPROOF_REFERENCE_TESTS=1 uv run --frozen --extra dense --extra routing --extra tracking --extra korean pytest -q
```

Use fresh outputs and the existing verified CUDA R2b/R3/D1 artifacts. Next
reproduce the original frozen R3-based VAR-CE alpha0.25 validation comparison
on CUDA without adopting new VCE weights or tuning alpha. After that, update
the combined held-out protocol before any T1/F1 inference. Historical test447
exposure remains part of the provenance; no untouched-test claim is restored.
