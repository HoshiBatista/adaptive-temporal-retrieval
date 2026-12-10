# NC8-C — controlled CE training-size diagnostic, 2026-12-10

Fixed before new fits. Previously observed development data only, no final-test claims.
Freeze N1 inner0 fast rankings/E5/candidates and its409score queries. Full CE reference
is the already completed N1 inner0 checkpoint trained on1241queries for2epochs.
Verify original manifest/weights/prediction hashes; do not retrain an identical reference.

Create nested group-prefix subsets at caps400/800 from those1241fit queries, using
SHA256 selection seeds1729/1730/1731 without labels. Keep whole query groups, record
actual counts. All409score groups excluded from all subsets. Full1241 reference shared
across3subset selections; these are not3independent full-model replications.

Train SIX new CEs from identical pinned base. Same original R3 config, optimization/
mining seed1729 for every run, fixed final2epochs, no HPO/early selection. Only training
query subset varies. E5/fast pools/labels/tokenization/corpus remain fixed. Same negative
mining uses train-only gold maps; never score-query gold as features or training targets.

Record candidate rankings/logits before metrics. For each query compute full-head100
alpha.25 global fusion and nDCG10/Recall10/100. Compare full-data CE minus each subset
procedure:6predeclared descriptive development contrasts, grouped2000bootstrap,
Bonferroni99.1667% across6; report all directions/regressions and gain-sign stability.
The dependent contrasts share the SAME full reference and409queries; do not concatenate
them into2454independent samples or claim general training-population uncertainty.

This isolates reranker training data conditional on a fixed E5/pool, not the combined
E5+CE change observed in NC8 retrospective analysis. Fixed epochs mean update counts
and training compute also vary; effect cannot be assigned solely to information volume.
No end-to-end/live selective-K latency or valid-time capability claim.

Sequential RTX5060Ti CUDA FP32/eager/TF32off, max384/batch64, same training batch/chunk
settings. No downloads or paid APIs. Estimated35–50minutes from old CE rates; session
limit90minutes. Stop on failure/drift/timeout, retain partials, no replacement seeds.
Raw root `artifacts/nc8_ce_size_v1`, aggregates `experiments/results/nc8_ce_size_v1.json`.
Commit protocol/code/plans before GPU execution. No reserved TEMPO queries opened.
