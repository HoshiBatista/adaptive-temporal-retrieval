# NC9 completed results and external terminal status

Generated after terminal queue states; CPU verification passed. No new neural inference.

NC9:6/6trajectories,12checkpoints,409development queries/399groups.
Matched-update comparisons are conditional on fixed E5/pools and three paired seeds.
Corrected levels: size/steps99.5833%, router99.2857%.
The external family was planned at98.3333% but was not evaluated to completion.

At matched optimizer steps, all six full-minus400 intervals include0. All three
full-data388-minus126step intervals are positive after correction. The seven router
contrasts remain inconclusive. These conditional results help separate the fixed-epoch
NC8 training-procedure effect from a claim that more distinct data necessarily improves
quality at the same update budget.

| Contrast | Delta nDCG10 | Corrected group interval |
|---|---:|---|
|full_minus400_seed1729_step126|+0.002077|[-0.008628,+0.011928]|
|full_minus400_seed1729_step388|+0.003341|[-0.008523,+0.015611]|
|high_minus_low_n400_seed1729|+0.013398|[+0.002378,+0.025097]|
|high_minus_low_n1241_seed1729|+0.014661|[+0.003762,+0.026936]|
|full_minus400_seed1730_step126|+0.001124|[-0.009790,+0.011231]|
|full_minus400_seed1730_step388|+0.006612|[-0.004512,+0.017916]|
|high_minus_low_n400_seed1730|+0.009796|[-0.000683,+0.022102]|
|high_minus_low_n1241_seed1730|+0.015283|[+0.005656,+0.026868]|
|full_minus400_seed1731_step126|-0.004418|[-0.014860,+0.006232]|
|full_minus400_seed1731_step388|+0.006387|[-0.004173,+0.016994]|
|high_minus_low_n400_seed1731|+0.007186|[-0.005055,+0.019783]|
|high_minus_low_n1241_seed1731|+0.017991|[+0.004810,+0.030574]|

Router primary contrasts (separate seven-comparison family):

- mean_generic_minus_single_generic: +0.001338, CI[-0.000815,+0.005554].
- mean_no_temporal_minus_single_no_temporal: -0.001903, CI[-0.009163,+0.003830].
- mean_full_minus_single_full: +0.003709, CI[-0.001029,+0.013305].
- single_no_temporal_minus_single_generic: +0.004102, CI[-0.000051,+0.014577].
- single_full_minus_single_no_temporal: -0.001588, CI[-0.016403,+0.012089].
- mean_no_temporal_minus_mean_generic: +0.000861, CI[-0.008912,+0.012436].
- mean_full_minus_mean_no_temporal: +0.004024, CI[-0.008434,+0.016637].

External terminal state: **stopped_by_user**.
External confirmation is INCOMPLETE. No complete external score is claimed.
Raw partials and ignored logs are preserved; see terminal metadata export.

Intervals crossing zero do not establish equivalence. Prior development exposure,
query/group dependence and three-seed scope remain. No official full-protocol
reproduction, native valid-time proof, novelty, p95 or live adaptive savings claim.
Raw datasets, embeddings, checkpoints and logits remain outside Git.
