# Nested train-only router experiment — N1, 2026-12-01

Freeze and publish this protocol, config, label-free group plan and complete code before
new fold inference. Existing Company train/internal-dev/validation and three T1 domains
have historical exposure. The outer split is a **procedural holdout for this experiment**,
not a pristine test or a claim that prior research never saw these labels. No new
validation495, test447, transfer or TEMPO evaluation, dataset relabeling, paid API or
model downloads. All models use already cached checksum-pinned base directories.

## Why nested rather than a naive router CV over OOF rows

Cross-fitted base outcomes are useful training targets. However, simply splitting those
rows again to evaluate a router can allow its fit targets to depend on base models trained
with labels from the router's evaluation fold. Prevent that path by excluding the outer
queries from **every** inner neural fit, router fit, cost fit and threshold calibration.
Evaluate the frozen policies once on the procedural outer groups.

## Fixed partitions and neural fits

Config: `configs/experiments/router_nested_cuda_v1.json`.
Plan: `configs/splits/router_nested_train_v1.json`, deterministically regenerated from
the frozen Company train groups with sklearn1.9.1 GroupKFold, shuffle/seed1729.
Outer: first of5 folds,408 queries. Router-fit pool:1650 queries. Four inner folds:
fit/score1241/409,1244/406,1221/429,1244/406. Inner score IDs cover1650 exactly once.
Outer model fit1650, score408. Existing query groups may retain residual semantic overlap;
unlabeled full30000-document corpus is shared, as in the original retrieval protocol.

Five fresh model pairs, each from pinned **base** weights. R2b3epochs, R3 2epochs,
fixed final checkpoints; no score-fold epoch selection or hyperparameter search. Reuse
the original R2b/R3 negative-mining, truncation, optimizer, batch and alias safeguards.
R3 keeps original Kiwi negatives; do not silently change its training task. All training
query/positive/sibling/qrel maps contain fit IDs only. Indexing and passage normalization
may use all unlabeled corpus text. Historical full-data fine-tuned checkpoints are never
used as initializers. One CUDA training process at a time, FP32/eager, no TF32.

Cache Kiwi top300 hits for2058 train query IDs only. For each fold, encode its score
queries with its own E5, fuse lexical/dense via frozen RRF300, save pre-deep features,
then run the fold CE. Arms: fast FT hybrid, full pure CE, global fusion and family fusion.
Both fused arms use alpha0.25, negative fast-rank z-score as the fast signal. Global
fusion normalizes/reranks all head100. Family fusion uses the existing tau0.5 components,
top100/touch10/min2, independent CE scoring on selected members, fixed family positions.
Do not reuse full-head timings as fabricated family savings. Save rankings/logits and
pre-CE decisions before computing published binary-qrel nDCG/Recall metrics.

## Offline router targets and inference boundary

For each inner score query and each fused arm: gain = deep-minus-fast nDCG@10;
cost = measured added-path seconds, including fusion and family clustering. Alternate
global/family execution order by query ordinal. Cost is an offline
target, never an inference feature. Train on all1650 OOF rows:

- gain Ridge(alpha1);
- log-cost Ridge(alpha1), predicted cost = exp(clip(logcost,-10,5));
- balanced logistic C1/max_iter5000 on gain>1e-12, as a simple learned baseline.

Median imputation + missing indicators + standardization; no learned neural router.
Only the existing19 pre-deep features are accepted. Utility score = predicted gain /
predicted cost. Gain-only and logistic scoring retained as controls. Nominal budgets
0.10/0.25/0.50, primary0.25; thresholds from fit score quantiles, floored at0 for
nonpositive gain/utility abstention. Strict '>' ties may undershoot a budget. Outer call
fractions may drift; never recalibrate thresholds on its outcomes or score distribution.

Fit an additional no-explicit-temporal-feature model, removing the original6 insertion/
year features plus query explicit-date count and query-date-match fraction. The encoder
still reads date-bearing text; this does not remove every temporal signal.

Router/cost parameters and thresholds are written **before outer model inference**.
Outer scoring loads that frozen JSON and saves decisions before CE. Evaluation replays
and checks exact decision parity. No gold coverage/ambiguity, actual cost or realized
CE score is allowed in the feature matrix.

## Comparisons and limits

Four primary nDCG contrasts at nominal0.25: utility versus expected random at achieved
call fraction, and utility versus density top-N at exactly the same call count, for
both global/family fusion. Group-bootstrap seed1729/5000 draws;95% and Bonferroni98.75%
intervals across these four tests. Learned advantage for an arm requires both adjusted
lower bounds positive. Always-fast/deep baselines, all budgets and both arms remain.

Secondary: Recall@10/100/300; gain/logistic curves; utility versus logistic top-N and
no-temporal top-N at matched calls; fixed Company-fit density threshold; modeled actual
added cost/pairs. Density/logistic matched-call controls are **batch feature-only**
diagnostics, not online threshold recalibration. Equal calls are not equal elapsed cost.
Also show random references matched to **expected mean incremental cost**, calculated
offline after inference; they are controls, not policies that observe future cost.
No global multiplicity guarantee over secondary curves. No choosing a winning arm or
budget after seeing the outer outcomes.

Inner neural fits use~60% of train and the final outer fit80%. That base-model/feature
shift may alter gain/cost predictions and call fractions; disclose it rather than fit
on outer data. One outer split and historical data exposure limit inference strength.

No new complete-request p95 claim: this experiment measures/model-composes incremental
CE cost. Earlier idle request timings concern different fixed models. Any final online
latency comparison needs a separately frozen idle-machine benchmark after training.

## Ordered execution / durable evidence

`prepare → inner0 → inner1 → inner2 → inner3 → router_fit → outer → evaluation → export`.
Root `artifacts/router_nested_cuda_v1`, durable status `queue/status.json`.
Queue requires clean pushed HEAD, freezes protocol/config/plan/source/script hashes,
stops on failure/drift and checks fold checkpoints/outcome provenance. No simultaneous
GPU jobs. Expected multi-hour runtime; no new model/data downloads.

Export aggregate-only JSON and a report after CPU replay of outer decisions/metrics/
intervals and weight/input hashes. Raw qrels/texts/ranks/targets and neural checkpoints
stay ignored. Scores/claims remain TBD until the jobs actually finish.

## Preparation validation (before execution)

Executed:516 CPU tests passed,1 optional Rust skip, existing SQLAlchemy warning;
Ruff lint/format and Git whitespace checks passed. Tiny CPU models exercise the actual
fixed-epoch training wrapper without hidden downloads or GPU tests. Cached pinned
base-model file checksums verified offline. A plan-only queue run validates the exact
query-group manifest and all new output paths without starting neural inference.

```bash
TEMPORALPROOF_REFERENCE_TESTS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
uv run --frozen --extra dense --extra routing --extra tracking --extra korean pytest -q
uv run --frozen ruff check .
uv run --frozen ruff format --check .
uv run --frozen --extra dense --extra routing --extra korean python \
  experiments/run_nested_router.py --plan-only --queue-dir artifacts/router_nested_plan_final_v1
```
