# M4.17 — Match-only permutation with passage availability fixed

Actual temporal features score grouped OOF nDCG@10 **0.199088**.
Three prespecified match-only shuffles score between **0.197018 and
0.197723**. Actual-minus-control intervals are positive for two seeds
and cross zero for the third. The experiment is a training diagnostic
of exact match assignment under the restricted feature scope.

## Fixed intervention

Keep each passage's availability indicator at its original position.
Within each query, permute only the match column among rows with known
query/document policy days. Unknown rows remain unknown. Use NumPy
SeedSequence([permutation_seed, query_id]) with the three seeds1729,
1730 and1731 fixed before outcomes. The indicators still total596
comparable pairs and187 matches over37 queries in every arm.

All model, weak-sampler, fitting-eligibility and grouped-fold settings
follow M4.15. Seeds affect the diagnostic feature permutation only.
Training fold assignment and model seed remain1729. The permutation
uses no judgments. Scalers and models fit on training groups and
predict held query groups. Fitting queries and pair counts are
verified identical to the actual-feature control.

This intervention preserves availability while disrupting match
assignment. It narrows the preceding joint permutation control,
which moved both availability and match indicators.

## Results

| Permutation seed | Shuffled nDCG@10 | Actual − shuffled | Paired group95% interval |
| --- | ---: | ---: | --- |
| 1729 | 0.197018 | +0.002070 | [+0.000293, +0.003991] |
| 1730 | 0.197723 | +0.001365 | [-0.000377, +0.003193] |
| 1731 | 0.197024 | +0.002064 | [+0.000450, +0.003978] |

The actual minus mean of the three control metric values is
**+0.001833**, interval **[+0.000482, +0.003369]**. The mean is computed
per query before source-group resampling. It is an aggregate diagnostic,
not an ensemble ranking or permutation p-value. Each interval uses
2,000 paired source-group resamples at seed1729.

The actual-feature model's primary comparison to hybrid still has
an interval containing zero. None of the shuffled arms passes its
hybrid promotion gate. All candidates and Recall1000.426433 remain
preserved. The benchmark supplies relevance labels but no gold
temporal applicability. Unjudged candidates may be relevant.

Three fixed seeds provide limited randomization coverage. Training
queries and text-derived parsers have been studied repeatedly.
The document feature scope remains M4.6 training representatives,
so these diagnostics do not establish performance under a complete
deployment corpus's availability patterns.

## Evidence and reproduction

All three arms replayed plan, model states, per-query evaluations and
summary byte-for-byte. Fit-query groups and pair counts match the pinned
actual control. The aggregate records its original per-query checksum
and the12 replay-file checksums. All303 source-enabled tests passed.
New tests cover passage-level availability preservation, match-count
preservation, unchanged unknown rows and zero/one-known-pair edge cases.

Local MLflow run is `227084c84ab74280bbfc5f23e0342ffe`. It contains
the summary aggregate and scalar metrics. Full model states and per-query
rows remain local. The fits run on CPU using existing GPU candidates.
[Aggregate](../experiments/results/m4_pair_match_shuffle_train500_v1.json)

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.pair_logistic --sampler stratified --temporal --shuffle-match --permutation-seed 1729 --output artifacts/m4/pair_match_shuffle_1729_v1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.pair_logistic --sampler stratified --temporal --shuffle-match --permutation-seed 1730 --output artifacts/m4/pair_match_shuffle_1730_v1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.pair_logistic --sampler stratified --temporal --shuffle-match --permutation-seed 1731 --output artifacts/m4/pair_match_shuffle_1731_v1
TEMPORALPROOF_REFERENCE_TESTS=1 uv run --frozen --extra tracking --extra dense --extra routing pytest -q
```

Repeat with fresh output directories for replay. Next compare an
availability-only learned arm to the actual temporal arm, holding
the training recipe fixed. This can quantify whether the exact
match feature adds value beyond the availability indicator.
