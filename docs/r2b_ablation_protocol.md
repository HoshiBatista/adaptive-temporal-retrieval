# R2b-A — Pre-registered ablations of the negative policy

**Frozen before any ablation run.** The R2b validation result (fine-tuned hybrid 0.3407) is
known; ablation outcomes are not. The study asks which parts of the R2b training signal
produce the gain.

## Design

Five runs of the unchanged `dense_finetune` pipeline, each with a config in
`configs/experiments/r2b_ablation_*.json`. Each config is the R2b config plus
`stop_after_epoch: 1`, and differs from the control only in the listed fields. Training stops
after epoch 1 of the same 3-epoch learning-rate schedule. Every ablation is therefore
compared at the same optimization stage, at one third of R2b's cost.

| Run | Negatives per example | Alias protection | Question |
|---|---|---|---|
| A0 control | 2 record siblings + 5 Kiwi top100 | on | Reproduces R2b epoch 1 |
| A1 no siblings | 0 + 7 Kiwi | on | Do judged version siblings matter? |
| A2 no lexical | 7 siblings (filled from Kiwi when a record has fewer) | on | Do topical cross-cluster negatives matter? |
| A3 in-batch only | none (other examples' positives only) | on | Do hard negatives matter at all? |
| A4 no alias protection | 2 + 5 | **off**: text copies of positives may be negatives and are not masked | Does the M4.11 alias fix matter? |

The fixed elements are the seed (1729), batch composition order, internal dev (190 train
queries), the fit set, the inference settings and the hybrid fusion. Epoch selection is
trivial because only epoch 1 exists. The internal-dev score is still recorded. The A0
internal-dev score is compared with the R2b `full_v3` epoch-1 value (0.2969) as a
run-to-run reproducibility check on MPS.

## Outcomes

- **Primary:** validation nDCG@10 of the fine-tuned **dense** arm, which is the trained
  component, for each ablation minus A0.
- **Secondary:** fine-tuned hybrid nDCG@10, and Recall@100 for both arms.
- Intervals: paired group bootstrap (2,000 draws, seed 1729), reported at 95% and at the
  Bonferroni level for four ablations (98.75%). An ablation counts as **harmful** when the
  Bonferroni interval for its primary delta lies entirely below zero.

## Caveats fixed in advance

- These results describe epoch-1 models. The selected R2b model used epoch 3.
- Validation was already used to report R2b. The ablations explain that result and do not
  select a new model, so no ablation replaces the R2b fast path.
- MPS kernels are not bitwise deterministic, so small A0-versus-R2b differences are
  expected and are reported rather than corrected.

## Execution

The runs are queued after the T1 transfer run because MPS has room for one training job
at a time. The comparison is made with
`python -m temporalproof.evaluation.r2b_ablation --runs artifacts/r2b_ablation --output ...`.

## CUDA results — 2026-12-01

The frozen one-epoch study has now completed on the reference GPU, with its
own A0. See [CUDA report](r2b_ablation_cuda_report.md). A1/A3 have negative
primary98.75% intervals; A2/A4 intervals include zero. Hybrid remains secondary.
A0 exactly matches the full CUDA R2b epoch1 checkpoint. These are separate
CUDA weights, not a claim of MPS bit equality. No model is selected from these
validation contrasts; all source summaries/checkpoints are retained locally.
