# Train-only nested router evaluation

Completed2026-12-01,16:34–18:30 Moscow (13:34–15:30 UTC),all9 jobs successful.
Total wall time1h56m14s; preregistered code `8eaf2c7`.

Procedural outer holdout408 queries; inner cross-fitted router targets1650 queries.
All Company data have historical exposure: this is not a pristine final test.
Each inner model pair starts from pinned base weights and excludes the outer groups.
Fixed3/2 epochs, no fold-score epoch selection. Router frozen before outer inference.
Global/family fusion alpha0.25, original candidate/truncation/temporal policies retained.

| Deep arm | Utility minus random at same calls | Utility minus density at same calls |
|---|---|---|
| global_fused | +0.000229 [-0.005729,+0.006389] | +0.003039 [-0.005613,+0.011843] |
| family_fused | -0.000010 [-0.002921,+0.003135] | -0.001029 [-0.004829,+0.002678] |

All four primary intervals include zero: utility routing superiority is **not established**.

| Method on procedural outer408 | nDCG@10 |
|---|---:|
| Fast hybrid | 0.309379 |
| Always global fusion | 0.334494 |
| Always family fusion | 0.313528 |
| Global utility, nominal25% | 0.315455 |
| Family utility, nominal25% | 0.310315 |

Always-global minus fast:+0.025115,95% group interval[+0.012943,+0.037365].
Always-family minus fast:+0.004149,95% interval[-0.000725,+0.009104]. These are
secondary descriptive comparisons, not corrected primary routing wins. No new method
is adopted from the procedural outer outcomes.

Primary budget0.25; group98.75% intervals adjust over four fixed primary comparisons.
Learned superiority for an arm requires both lower bounds positive. All budgets and
both deep arms are retained. Secondary logistic/gain/explicit-temporal-feature controls
and random references at matched expected CE cost are in the aggregate JSON. These
comparisons are exploratory; no global correction over the secondary curves.

Timings model selective incremental CE costs from offline outcomes; no complete request
or p95 service-latency claim. Equal calls are not equal elapsed cost. Cost model uses
only pre-deep features at inference; measured deep latency/gold enters offline targets
and evaluation only. CE score/gain/true relevance never enter the feature whitelist.
The no-temporal ablation removes explicit temporal metadata features, not date content
already represented by the encoder. Target models train on~60% of train versus80% for
the outer model: this covariate shift is disclosed, not hidden by recalibration.

No new validation495/test447/transfer inference, no dataset relabeling, no paid API or
model downloads. Frozen fit/outcome hashes and outer decisions/metrics/intervals passed
CPU replay. Neural weights, raw predictions/texts and detailed target rows remain ignored.
See `experiments/results/router_nested_cuda_v1/` and `router_nested_protocol.md`.


Before committing results, rechecked all9 queue summary hashes, all5 E5/CE checkpoint
pairs and public-export parity; outer pre-CE decisions, metrics and intervals replayed
on CPU. Only documentation and aggregate results changed after the516-test code freeze.
Raw datasets, detailed target rows, model states and prediction files remain ignored.
