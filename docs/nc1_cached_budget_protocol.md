# NC1-P: train-only cached budget pilot — 2026-12-08

Fixed before this detailed pilot. Historical N1 outcomes/base models are already observed;
this is development evidence, not a fresh confirmatory test. No final evaluation winner
is selected here. Only N1 inner0–inner3 cached predictions (1650 router-fit train queries)
are authorized. Do not read outer prediction/outcome files, Company validation/test or
transfer outcomes for this pilot. Preserve all old artifacts/configs/results.

- Verify original N1 plan, split, fold/weight/prediction/outcome hashes and exact OOF
  query/group exclusions. Reuse held-fold logits; no new model inference or fitting.
- Budgets K=[0,10,25,50,100], alpha0.25. For K>0, recompute CE and negative-fast-rank
  z-normalization within the first K fast candidates, stable fast-position ties;
  append the original tail unchanged. K=0 is fast. All arms retain the same full pool.
  Cached full-head logits may be used offline only, never as online routing features.
- Require K100 ranking/quality parity against N1 cached global_fused for every query.
  Record nDCG10, Recall10/100 and paired descriptive group95% intervals versus fast.
  These intervals are conditional on old base fits, unadjusted, not confirmatory claims.
- Record CE pairs=K as a budget unit. Cached replay is NOT actual selective-K timing;
  batch-sensitive logits may differ when newly scoring K. New GPU timing/parity is required.
- Compute gold-dependent multiple-choice-knapsack optimum under average pair caps25/50
  as an offline upper bound. It is not a learned policy, achievable online score or proof
  of learnable signal. Compare it to the best fixed K meeting the same cap.
- Export aggregates only; raw per-query pilot rows remain ignored. No budget or feature
  selection based on final held-out labels. Use this pilot to decide whether NC2 is worth
  attempting, then preregister NC2 and a fresh evaluation separately.

This pilot does not complete the final-hybrid ablation, valid-time capability evaluation,
external overlap audit, learned-budget comparison, GPU latency study or thesis delivery.
