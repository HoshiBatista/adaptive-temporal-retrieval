# NC8-C — controlled CE training-size diagnostic results

Completed 2026-12-10 at16:26:05UTC/19:26:05Moscow, elapsed2127.20s (35min27s).
All six jobs returned0. Protocol/code/plans frozen at74055fb; original full-data
reference reused, no reserved-domain or final-test inference.

[Protocol](nc8_ce_size_protocol.md),
[numeric export](../experiments/results/nc8_ce_size_v1.json).

Fixed E5/fast pools, same409score queries/399groups. Full CE trained on1241queries
has global-fusion nDCG@10=.339307. Three label-free selection orders1729/1730/1731
produce nested400/800query subsets. Optimization seed1729 throughout, final2epochs.

| Selection seed | CE fit queries | Fusion nDCG@10 | Full minus subset | Group interval99.1667% | Full gains/regressions/ties |
|---|---:|---:|---:|---|---|
|1729|400|.301678|+.037628|[+.019762,+.056569]|129/64/216|
|1730|400|.304803|+.034503|[+.018009,+.050035]|124/71/214|
|1731|400|.303858|+.035448|[+.018452,+.052886]|122/65/222|
|1729|800|.324258|+.015048|[+.003468,+.026180]|92/60/257|
|1730|800|.331154|+.008153|[-.001172,+.018271]|73/62/274|
|1731|800|.330986|+.008320|[-.002917,+.018929]|74/64/271|

Intervals:2000group bootstrap draws, seed1729, Bonferroni across six predeclared
contrasts. All400query contrasts exclude0; only one800query contrast excludes0.
The other two are inconclusive, not proof of equivalence. There are regressions
in every comparison. Recall@100=.609821 throughout, consistent with fixed candidates.

Gain-target sign agreement relative to the full reference is77.26–79.46% for400
and86.55–88.26% for800. This supports training-procedure sensitivity of router
targets conditional on these fixed candidates. It does not establish that this
alone explains the prior learned-router results or that a new router will improve.

All comparisons share the same full reference and409queries:2454prediction traces
are not2454independent queries. These are development diagnostics, not three
independent full-pipeline replications. Fit composition and training update count
vary with subset size at fixed epochs; E5 size effects are not measured here.
No valid-time, novelty, end-to-end latency or external generalization claim.

Validation: original reference hashes; frozen source/protocol/plan/config against
74055fb; source SHA34d387a623e54c303d2b630ef231651988937700edbef1f5fa28220972402362;
all six checkpoint/prediction/outcome/summary hashes and2epoch/no-drop schedules;
CUDA FP32/TF32off on RTX5060Ti. Full CPU replay from saved logits reproduces all
2454rankings, per-query nDCG/Recall, aggregate metrics, six corrected intervals,
gain/regression counts and sign tables. No new model inference during verification.
`uv run pytest -q tests/test_nc8_diagnostics.py`:3passed. Full suite before execution:
666passed/6optional skips; no source code changes since that check.

Raw weights/text/logits remain ignored under `artifacts/nc8_ce_size_v1`.
GPU queue finished and source freeze ended. Next: external access/rights, overlap
and evaluator gates from [NC8 evidence report](nc8_evidence_report_ru.md).
