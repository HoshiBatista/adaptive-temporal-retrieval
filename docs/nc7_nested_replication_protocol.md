# NC7 — two additional nested procedural holdouts, fixed nonlinear gain baseline

Declared2026-12-09 before new fits/outcomes. User explicitly authorized approximately
3–4hours GPU work to strengthen the thesis. One RTX5060Ti16GB; no downloads/APIs.
Maximum worker budget4hours, timeout preserves incomplete attempts and forbids a
completed pooled result if any fit is missing. Runtime forecast uses previous actual
N1 epoch and scoring times plus new training-only example counts, not idle padding.

## Question and interpretation

Does a single predeclared nonlinear pre-deep gain baseline generalize better than Ridge
on additional query-group procedural holdouts, and beat a histogram-matched random
assignment? Existing N1/NC2/NC6 null/inconclusive results stay unchanged. No promise of
improvement/novelty. This limited replication also tests whether the negative finding
persists; it is not an unlimited search for favorable hyperparameters.

All Company train2058 has historical exposure. New outer groups are excluded from
every fit for THEIR block, but are not pristine research test data. No new Company
validation495/test447, transfer or TEMPO evaluation, no opening reserved datasets.
Results cannot establish independent external generalization or valid-time ability.

## Partitions and neural fits

- Same original grouped GroupKFold5/shuffle/seed1729; choose outer indices1and2,
  fixed without labels/outcomes. Index0 remains historical N1 reference, excluded from
  new primary aggregation. Each outer gets4inner folds of its remaining training pool.
- Preserve original N1 plan bit-for-bit when index0 is requested. Commit both new plans,
  configs and label-free hashes before launch. New outer queries/groups must be disjoint
  across blocks; every inner fit and score partition must exclude its block's outer.
- Five fresh E5+CE pairs per block: inner0..3, outer. TEN pairs/twenty networks total.
  Same pinned base initializers, R2b3epochs/R3 2epochs, fixed FINAL epochs, no scoring-fold
  model selection. Original optimizer/negatives/tokenization/RRF300, alpha.25, FP32/eager,
  TF32off, CUDA-only, one training process at a time. Strict record exclusion is OFF,
  matching N1. Do not initialize from historical full-data fine-tuned checkpoints.
- Reuse only verified original train2058 lexical cache (label-free BM25). Copy to each
  new root with explicit reuse metadata and new plan binding; do not modify originals.
- Main data boundaries remain training-only restricted query/gold maps. Corpus text may
  be shared unlabeled as before. All outcomes/per-query IDs/checkpoint hashes retained.

## Router fits, all fixed before outer inference

Inner OOF targets: nDCG10(K)-nDCG10(fast), K=[0,10,25,50,100], prefix-normalized
fusion alpha.25, unchanged tail. Full-prefix100 rank/metric parity required.
Two model classes, each on full/no_temporal/generic feature sets, same19-feature
whitelist and ablations as NC2. No CE logits, actual deep duration or gold as online features.

- Ridge(alpha1): original median+missing indicators+standardization portable NC2 model.
- RandomForestRegressor:128trees,max_depth6,min_samples_leaf20,max_features1.0,
  bootstrapTrue,random_state1729,n_jobs1; median imputation/missing indicators,
  multioutput4gain regressions, no scaling. One fixed configuration, no HPO or early stop.
  Export public tree arrays via JSON, not pickle; require numpy/sklearn prediction parity.
- Caps25/50 mean pairs. Argmax(predicted_gain-lambda*K), ties smallerK. Calibrate lambda
  only on inner predictions with NC2's80-step monotonic binary search, lambda>=0.
  Fixed lambda on outer; disclose realized pair drift even overspend.
- Serialize6models and12policy variants before starting the outer model pair.
  On outer, serialize ALL budget decisions from pre-deep features BEFORE any CE call.
  Save model/decision hashes, verify portable replay and features against prediction trace.

## Comparisons and outputs

All5fixed K; exact histogram-shuffle expected quality and one seed1729 shuffle for each
policy. Same candidate pools/qrels; report nDCG10, Recall10/100/300, pairs/histograms,
gains/regressions. Controls with a shared nominal cap can have different realized pairs.
This is cached prefix QUALITY replay from full-head logits, not live selective-K timing;
do not fabricate p50/p95 or scale head100 time proportionally. New base-model incremental
timings/profile are recorded by N1 code but not matched latency for the budget policies.

Primary pooled development family: forest_full-minus-ridge_full at caps25/50 and
forest_full-minus-its-histogram-random-expectation at caps25/50, FOUR contrasts.
Pooled predictions cover each new outer query once; query groups disjoint across blocks.
Paired grouped bootstrap5000/seed1729, Bonferroni98.75% intervals. Conditional on these
trained base models and observed histograms; not training-population uncertainty.
Per-fold results and feature ablations: descriptive95%, not additional confirmations.
Report fold heterogeneity; do not treat two outer blocks as independent datasets or
pool the historical N1 fold0 into this family. No selecting the best new model/fold.

Queue stops on failure, source/config/input drift or4hour deadline; retain logs and
partial checkpoints, no replacement seed, no outcome-based extension. Fit both blocks
regardless of interim results if within budget. A timeout means incomplete study.
If the nonlinear baseline still lacks a defensible advantage, preserve the negative
finding and prioritize valid-time/overlap/fresh-evaluation or candidate/fusion research
rather than automatically starting a larger router search.

Root ignored `artifacts/nc7_nested_replication_v1`, status/logs and per-block artifacts.
Export aggregates `experiments/results/nc7_nested_replication_v1.json` and a concise
generated report only after10successful pair jobs and both evaluations.
Source/protocol/configs/plans committed before start; no competing GPU jobs or source
edits while running. Documentation-only handoffs do not change source snapshot.

```
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
.venv/bin/python -u experiments/run_nc7_nested_replication.py
```
