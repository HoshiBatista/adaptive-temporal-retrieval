# Version CE CUDA training — 2026-12-01

Version CE improves record-pool version selection but reduces the alpha0.25
VAR-CE development score. It is not adopted from this experiment alone.
All evaluation is on190 internal-dev training queries; no validation or test
labels are used. No significance claim is made from the aggregate means.

The [CUDA config](../configs/experiments/cuda_20261201/version_ce_v1.json)
changes device and the R2b/R3 dependency paths only. Starting weights exactly
match the selected CUDA R3 epoch2 checkpoint. Training uses4263 version groups,
20,040 date/duration counterfactual passages,267 steps and one epoch, seed1729.
Counterfactuals are synthetic training negatives, not new published temporal
gold judgments. Their semantics remain a limitation of the training recipe.
Training took290.3s; complete job wall time about5m47s.

| Internal-dev metric | R3 start | Version CE |
| --- | ---: | ---: |
| Record-pool nDCG10 | 0.772859 | 0.784107 |
| Record-pool success@1 | 0.600000 | 0.652632 |
| Fast hybrid nDCG10 | 0.319504 | 0.319504 |
| VAR-CE alpha0.25 nDCG10 | 0.329777 | 0.319270 |
| VAR-CE alpha1.0 nDCG10 | 0.321265 | 0.320154 |

At alpha0.25, the before/after delta is−0.010507 and the trained score is
slightly below fast. Improved pool accuracy therefore does not establish a
useful end-to-end reranker. The runner did not export paired VCE per-query
outcomes, so no paired interval can be recovered from these means; none is
fabricated. Repeated-use internal dev also is not independent confirmation.
No alpha or held-out operating point is selected after inspecting validation.

Checkpoint: `artifacts/cuda_20261201/vce_full_v1/checkpoint/model.safetensors`,
SHA256 `9a4fff2f83f81c353626079c429d57cef2544bc530493fa5bcc94b696b059ce0`.
Both its hash and the starting R3 hash were verified. Weights and generated
counterfactual text remain ignored/local.

[Aggregate](../experiments/results/cuda_20261201/version_ce.json) ·
[Queue manifest](../experiments/results/cuda_20261201/manifest.json).
Before any validation of a changed VAR arm, define the checkpoint/alpha and
retain these negative development findings. T1/F1 remain paused.

```bash
uv run --frozen --extra dense --extra routing --extra tracking --extra korean python -m temporalproof.evaluation.version_ce --config configs/experiments/cuda_20261201/version_ce_v1.json --output-dir artifacts/cuda_20261201/vce_full_v1
```

Use fresh outputs; see [execution record](cuda_pending_runs_20261201.md).

## Paired follow-up

[VCE-D1](vce_diagnostic_report.md) now exports paired internal-dev evidence and
reproduces these means. Pool nDCG delta interval[−0.007670,+0.029581] includes
zero; alpha0.25 retrieval delta interval[−0.017958,−0.003518] is negative.
The original aggregate-only limitation above describes the first runner;
paired uncertainty is now measured without retraining or held-out scoring.
