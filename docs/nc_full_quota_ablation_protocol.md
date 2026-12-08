# NC-A1: full-schedule sibling-quota ablation — 2026-12-08

Declared before the new runs; old A0/validation outcomes are known. This is a
controlled development comparison, not a new held-out test. User authorized the
research cycle and GPU work. One RTX5060Ti16GB, sequential three seeds1729/1730/1731.

For each seed reuse the verified completed CUDA R2b A0 (2 explicit source-record
sibling negatives +5 lexical negatives). Train a new arm from the same pinned base:
0 explicit siblings +7 lexical negatives, otherwise identical full3-epoch schedule,
seed-specific internal-dev split, optimizer/batching/alias protection/token lengths,
Kiwi corpus and epoch-selection policy. Select best internal-dev dense epoch, ties earlier,
exactly as A0; this is a full3-epoch procedure comparison, not fixed-final-epoch inference.

Before GPU training require identical ordered (query,positive) example support, batches'
example counts and7 negatives per example at each epoch for both policies. Verify
training-only cached lexical ranking hash and record actual source-record sibling
exposures in both arms. Never use validation/test labels to construct negatives.

Critical interpretation: removing an explicit quota does NOT exclude siblings from
BM25 negatives; record membership is not validated gold version-chain identity.
This estimates the effect of explicit negative prioritization in the final training
procedure. It does not isolate a pure temporal skill or establish the effect of
removing every sibling. True exclusion/common-support and temporal-capability studies
remain separate planned experiments, not silently equated with this arm.

Primary endpoint: no-quota minus A0 validation hybrid nDCG@10, one contrast per seed,
paired group intervals98.3333% across3 contrasts,2000 draws, seeds fixed. Report dense
as descriptive secondary95%, selected epochs and all seeds. Same validation is reused;
seed comparisons are dependent and do not provide a population replication CI.
No alpha/model/seed choice based on the outcome. No Company test447/transfer inference.

Baselines:
- seed1729: artifacts/cuda_20261201/r2b_full_v1
- seed1730/1731: artifacts/cuda_20261201/robustness/seed{seed}/r2b

Configs: configs/experiments/nc_full_quota_v1/no_quota_seed{seed}.json.
Raw runs/status/preflight: artifacts/nc_full_quota_v1 (new directory required).
After all3 successes export only aggregates to experiments/results/nc_full_quota_v1.json.
Stop queue on source/config/input drift or job failure; retain partial output, never overwrite.
Source must be committed before execution. Models use CUDA explicitly; CPU fallback forbidden.
