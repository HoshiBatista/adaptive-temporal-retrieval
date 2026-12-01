# VAR train error analysis — fixed R3 family fusion

Company training internal-dev190 queries/184 groups only; no fit or new held-out inference.
This set has already been used for epoch/method selection and router training: this is
retrospective exploratory diagnosis, not independent evidence. Config/protocol:
`var_components_cuda_v1.json`, `var_components_protocol.md`.

Cached original familyalpha0.25 gives fast0.319504 → VAR0.329777. Paired mean delta
+0.010273, descriptive group95% interval[+0.004289,+0.016947]. There are17 metric gains,
4 regressions and169 unchanged outcomes. The positive internal-dev result does not
replace the inconclusive main-seed Company validation result.

## Where changes occur

VAR changes full rankings for144/190 queries but nDCG@10 for only21. Family CE without
fusion changes186 rankings. Fusion keeps the original metric on30 queries where pure
family CE changes it; that includes potentially beneficial and harmful changes, so it
is not an unconditional protection guarantee.

| Diagnostic slice | Queries | Mean VAR-minus-fast | Gains / regressions / unchanged |
|---|---:|---:|---|
| date_absent | 0 | undefined | — |
| date_present | 190 | +0.010273 | 17 / 4 / 169 |
| hybrid_margin_gt0.1 | 57 | +0.012694 | 4 / 1 / 52 |
| hybrid_margin_le0.1 | 133 | +0.009235 | 13 / 3 / 117 |
| judged_positive_head | 150 | +0.013012 | 17 / 4 / 129 |
| max_family_size_gt2 | 189 | +0.010327 | 17 / 4 / 168 |
| max_family_size_le2 | 1 | +0.000000 | 0 / 0 / 1 |
| mixed_judgments_selected | 100 | +0.019519 | 17 / 4 / 79 |
| mixed_source_records | 40 | +0.003857 | 2 / 1 / 37 |
| no_judged_positive_head | 40 | +0.000000 | 0 / 0 / 40 |
| pairs_11_20 | 108 | +0.010129 | 8 / 1 / 99 |
| pairs_gt20 | 48 | +0.015500 | 7 / 2 / 39 |
| pairs_le10 | 34 | +0.003351 | 2 / 1 / 31 |
| single_source_families | 150 | +0.011984 | 15 / 3 / 132 |
| uniform_judgments_selected | 90 | +0.000000 | 0 / 0 / 90 |

All190 queries have an explicit date according to the existing parser. This sample
cannot compare date presence against absence; date mention alone is not a useful
binary discriminator here. Date-role correctness remains unmeasured.

Forty queries have no judged-relevant document in the head100: reordering cannot recover
a missing candidate. Ninety queries have no selected family mixing judged-positive and
nonjudged members; their nDCG is invariant to within-family binary-relevance reordering.
These sets overlap; do not add40+90. The remaining100 include all17 gains and4 losses,
but79 still show no nDCG change. These gold-derived conditions are diagnostic bounds,
**forbidden inference-time router features**. Nonjudged is not proven irrelevant.

Larger families/pair counts show different point gains, but post-hoc slices are not
causal results or a validated routing rule. Most families belong to a single source
record; record membership is a provenance proxy, not gold version-family identity.
Only one query has no selected family larger than2. Mathematically, for a two-member
family with distinct fast ranks and alpha0.25, z-fusion preserves fast order regardless
of CE preference (fast/CE z-differences have magnitude2); this tested property does
not explain most of this sample, where larger families are present.

## Fixed regression examples (ID-only)

| Query ID | nDCG delta | Judged-positive movement inside top10 |
|---|---:|---|
| 2055 | -0.061443 | doc30550:2→4, doc30552:4→3, doc30555 stays1 |
| 2353 | -0.045681 | doc33532:4→7 |
| 479 | -0.034947 | doc14795:4→6 |
| 116 | -0.019807 | doc11162:7→9 |

These losses are rank demotions of published positives; all listed positives remain
in top10. They do not prove an answer is factually or temporally false. Worst-five
selection by metric delta then query ID was fixed in the protocol; only four regressions
exist. Five largest gains and the same features are in the public aggregate. Full query/
passage texts and before/after details stay in ignored `cases_private.jsonl`.

## Reproduction

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
uv run --frozen --extra dense --extra routing --extra korean python -m temporalproof.evaluation.var_components \
  --config configs/experiments/var_components_cuda_v1.json --phase errors \
  --output-dir artifacts/cuda_20261201/var_errors_REPLAY
```

Use a new output directory. Original run: `artifacts/cuda_20261201/var_errors_v1`.
Aggregate: `experiments/results/var_components_cuda_v1/errors.json`. CPU export replay
verified cached metrics. No benchmark label, dataset, checkpoint or default method changed.
