# VAR fixed-logit component ablation — CUDA training internal-dev

190 training internal-dev queries/184 groups, frozen R3, same head100 candidates, same
full-head logits for every component control, no training or held-out scoring. Config
`configs/experiments/var_components_cuda_v1.json`, protocol `var_components_protocol.md`.

All arm ranks, logits and fifty within-family shuffle controls were persisted before
metrics. Only190 full-head calls (19000 pairs); controls require no extra inference.
This diagnostic measures components, not selective request latency. The original
independent family-only ranks and full-CE metrics reproduce with zero mismatches.

| Arm | Mean nDCG@10 | Mean Recall@10 |
|---|---:|---:|
| family_ce | 0.321265 | 0.403246 |
| family_fast_only | 0.319504 | 0.397982 |
| family_fused | 0.329777 | 0.400614 |
| fast | 0.319504 | 0.397982 |
| global_ce | 0.219804 | 0.288596 |
| global_fused | 0.353719 | 0.422982 |
| independent_family_fused | 0.329777 | 0.400614 |
| shuffled_family_fused | 0.307562 | 0.392465 |

Secondary CPU replay: Recall@100=0.609035, Recall@300=0.736579.
Head100 membership is invariant across arms, so candidate Recall@100 is unchanged.
Relevant documents are published binary positive IDs; nonjudged relevance is unknown.

| Predeclared contrast | Paired delta | Group98.3333% interval |
|---|---:|---|
| ce_signal: family_fused minus shuffled_family_fused | +0.022215 | [+0.011988,+0.034056] |
| family_constraint: family_ce minus global_ce | +0.101461 | [+0.050765,+0.154391] |
| fusion: family_fused minus family_ce | +0.008512 | [-0.007695,+0.027175] |

Family restriction substantially mitigates the damage of **unrestricted pure CE** under
identical logits. This contrast does not establish a large family-CE gain over fast:
family CE0.321265 is close to fast0.319504. Real CE logits beat the shuffled-family
control, so the component contains useful ordering signal on this reused development
sample. Fusion versus pure family CE has a positive mean but an interval crossing zero;
its additional benefit is not established by this ablation.

The secondary global fused arm reaches0.353719, above family fused0.329777 in point mean.
It uses100 pairs and changes both normalization scope and reordering constraints; it
is not a clean isolation of family restriction against family fusion. It is an exploratory
lead for later training-fold comparisons, **not an adopted new method or a reason to
retune already observed transfer domains**. Its latency is not measured by this run.

The shuffled control averages50 fixed, query/family/replicate-hash-seeded permutations.
Across replicate aggregate means, SD0.005627 and Monte Carlo SE0.000796. Paired intervals
condition on these finite controls; they are not exact permutation p-values and do not
include population uncertainty over model training seeds. The three primary contrasts
use5000 group-bootstrap draws with Bonferroni within this exploratory family. Reused
internal-dev precludes fresh confirmation or a novelty claim.

All four parity checks are zero: fast-only full ranks; cached family full ranks;
cached family metric; cached global CE metric. Fast-only is an exact negative control:
clustering without changing order cannot improve ranking. No new VCE/checkpoint/alpha
or router policy is selected from this run. No validation/transfer/test inference.

## Validation and replay

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
uv run --frozen --extra dense --extra routing --extra korean python -m temporalproof.evaluation.var_components \
  --config configs/experiments/var_components_cuda_v1.json --phase ablation \
  --output-dir artifacts/cuda_20261201/var_components_REPLAY
uv run --frozen --extra routing python experiments/export_var_components.py \
  --config configs/experiments/var_components_cuda_v1.json \
  --output-dir /tmp/var_components_export_REPLAY
```

Both commands need new output directories. The second command replays the original
saved ranks/logits, metrics, all aggregate means and primary paired intervals on CPU;
it does not execute a model. Export is aggregate-only, raw text/ranks/weights stay ignored.
Pure CPU unit tests cover shared-logit constraints, tie behavior, zero/one-alpha boundaries,
two-member fusion identity, invalid scores, within-family seeded permutations and the
predictions-before-metrics contract with one model call per query.

Evidence: `experiments/results/var_components_cuda_v1/ablation.json`.
Next: independently cross-fitted training targets before larger router learning, with
explicit full/global-fusion versus family-fusion cost controls. This later training is
not launched by the current diagnostic increment.


Final checks:500 tests passed with `TEMPORALPROOF_REFERENCE_TESTS=1` and
`uv run --frozen --extra dense --extra routing --extra tracking --extra korean pytest -q`;
one optional Rust skip and the existing SQLAlchemy warning. Ruff lint/format and Git
whitespace checks passed. GPU inference, original cached parity and CPU aggregate/CI
replay completed; larger cross-fitted router training and new held-out evaluation unrun.
