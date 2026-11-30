# M4.24 — Training-group robustness of the fixed date gate

The remaining-training cohort keeps a positive nDCG@10 point delta in all
five fixed group-hash buckets. Removing its five largest positive-contribution
groups leaves a **+0.000762** delta versus hybrid. Train500 OOF is more
sensitive: removing three such groups changes the delta to **−0.000829**.
This is retrospective robustness analysis of the unchanged M4.22 gate.
It adds no independent confirmation or new validation/test evaluation.

## Inputs and declared diagnostics

The evaluator checksum-verifies M4.22's plan and both per-query files, the
frozen split and M4.20's confirmation-selection plan. Its own plan is written
before reading the source metric rows. It checks canonical train500 membership,
remaining-training membership, disjoint cohort groups, fixed-gate outcome parity
and unchanged candidate Recall100. Only training artifacts are opened.

The two cohorts retain their original prediction modes: grouped OOF for
train500 and a train500-fitted frozen model for the other 1458 queries.
Their outcomes were observed in earlier stages; the gate was motivated by
validation failures. Neither weights nor query/document date parsers nor
routing conditions change. Original model-fitting exclusions and shared
unlabeled-corpus scope remain those of M4.20/M4.22.

Declared diagnostics are equal-group versus query-weighted deltas, all
leave-one-group-out means, removal of the largest 1/3/5 positive group sums,
five buckets assigned by SHA256("M4.24:" + group_id) modulo 5, and 2000
uniform random query-budget controls. These buckets partition fixed predictions;
they are not additional cross-validation fits. Outcome-based group removals
are influence diagnostics and never become exclusions in the routing policy.

## Group influence

| Diagnostic | Train500 OOF | Remaining train frozen |
| --- | ---: | ---: |
| Queries / groups | 500 / 493 | 1458 / 1441 |
| Model calls | 37 | 118 |
| Query-weighted nDCG delta | +0.000763 | +0.001577 |
| Equal-group-weighted delta | +0.000774 | +0.001595 |
| Leave-one-group-out range | [+0.000150, +0.001202] | [+0.001371, +0.001718] |
| Remove top 1 positive group | +0.000150 | +0.001371 |
| Remove top 3 positive groups | −0.000829 | +0.001056 |
| Remove top 5 positive groups | −0.001373 | +0.000762 |
| Positive / negative / zero groups | 6 / 6 / 481 | 25 / 9 / 1407 |

The original paired-group 95% intervals are reproduced: train500
[−0.001432, +0.003272], remaining train [+0.000498, +0.002773]. They resample
whole groups 2000 times at seed 1729 with query-weighted means. Group-weighted
means are descriptive alternative weighting, not separately selected primaries.

Five fixed hash-bucket nDCG deltas are:

| Bucket | Train500 OOF | Remaining train frozen |
| --- | ---: | ---: |
| 0 | +0.001995 | +0.001638 |
| 1 | +0.003906 | +0.001510 |
| 2 | 0.000000 | +0.003010 |
| 3 | +0.001601 | +0.000367 |
| 4 | −0.004546 | +0.001131 |

These small buckets carry no separate significance claim. Recall10 mean
deltas are +0.000500 and +0.001715, respectively. All five existing quality
metrics receive influence diagnostics; full values are in the aggregate.
No quality/recall conclusion supersedes M4.23's inconclusive validation gain
and lower Recall10 relative to hybrid.

## Matched random-call control

For each cohort, each simulated policy uniformly chooses exactly 37 or 118
queries without replacement, then substitutes their cached always-temporal
outcomes. Selection uses no query outcome. Scores are calculated afterward;
cached model outcomes are offline evaluation inputs, never routing features.

| Cohort | Date-gate nDCG delta | Expected random delta | Random-policy 95% range |
| --- | ---: | ---: | ---: |
| Train500 OOF | +0.000763 | +0.000074 | [−0.001114, +0.001253] |
| Remaining train frozen | +0.001577 | +0.000208 | [−0.000337, +0.000759] |

The remaining-train gate point lies above this random-policy range; train500
lies inside its range. The range describes 2000 random policy draws at fixed
outcomes, not a query-group confidence interval or a selection-adjusted test.
Matching calls to a small linear scorer does not establish equal runtime or
neural cross-encoder cost. No latency measurement is added in this stage.
Cached CPU analysis needs no new GPU inference or download.

## Verification and reproduction

Final-source runs match byte-for-byte in plan, per-group evidence and summary.
All **327 source-enabled tests passed**, including whole-group removal,
query/group weighting, exact random-budget limits, determinism and train-only
scope/bypass enforcement. Ruff and diff checks pass. The existing SQLAlchemy
deprecation warning remains. Initial formatting findings were fixed and both
runs were repeated at fresh v2 paths; earlier local evidence is preserved.

Local MLflow run `bf8620b87c8441099628f5856e7f16cf` is FINISHED. It contains
only the allowlisted aggregate; per-group evidence remains ignored/local.
[Aggregate](../experiments/results/m4_date_gate_robustness_train_v1.json)

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.gate_robustness --output artifacts/m4/date_gate_robustness_train_v2
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.gate_robustness --output artifacts/m4/date_gate_robustness_train_replay_v2
uv run --frozen --extra tracking --extra dense --extra routing python experiments/export_gate_robustness.py --run artifacts/m4/date_gate_robustness_train_v2 --replay artifacts/m4/date_gate_robustness_train_replay_v2 --output experiments/results/m4_date_gate_robustness_train_v1.json --mlflow
TEMPORALPROOF_REFERENCE_TESTS=1 uv run --frozen --extra tracking --extra dense --extra routing pytest -q
uv run --frozen --extra tracking --extra dense --extra routing ruff check .
uv run --frozen --extra tracking --extra dense --extra routing ruff format --check .
git diff --check
```

Use fresh outputs. Next freeze the full final-comparison protocol, including
candidate generation, exact weights/parsers/gate, primary and secondary
contrasts, group bootstrap and timing boundaries. Preserve this train500
fragility and the validation provenance. Final test remains closed; an
adaptive expensive-reranker advantage is still unestablished.
