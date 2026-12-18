# NC13 — bounded diagnosis, independent API measurement and completion

2026-12-18, user explicitly authorizes all listed follow-ups and milestone commits.
NC12 external/controller remain terminal failed. No test447 reopening, router refit,
new model selection or tuning on external outcomes. Raw data/tensors stay ignored.

1. GPU runtime-only pilot on the slow HSM block73728:77824, fixed64longest texts
   by (length,original offset), independent of relevance labels. Same pretrained E5,
   passage512, FP32/eager/TF32off. Batch16/32/64 in isolated processes,60second cap each,
   one warmup and two measured64document sweeps. Record CPU tokenization, H2D, forward,
   pooling/D2H, actual input shapes, inference flags, CUDA memory and driver samples.
   Compare embeddings to original64batch cached vectors; report bitwise and max-error
   results without calling an approximate match exact. Do not silently change a cache's
   batch identity. Whole pilot cap5minutes; stop children/process groups on failure.
2. Independently run the already declared six-method1200request Company validation
   workload with exact frozen NC12 deployment and policy, fresh server, no GPU overlap.
   External completion is not required: record its actual terminal state, do not forge
   a finished status. Same seeded100queries, concurrency1/2, three warmups per method,
   startup10min/measurement20min caps. Primary quality contrast remains adaptive minus
   same-rate random expectation,95%paired group CI,2000draws/1729; c1only for quality.
   Reused validation is not fresh confirmation. Raw ranks/metrics/route/CE counts replay
   on CPU. This is measured latency, not a production or equal-ms superiority claim.
3. Resume external only after runtime pilot. Preserve failed roots and their terminal
   hashes. Use a new continuation root with verified completed history and caches,
   identical ranking/weights/precision/tokenization/batch64 if pilot supports them.
   Another numerical recipe must be separately declared; no mislabeled cache reuse.
   Original1101queries/1097groups/three-contrast family unchanged. No pooling incomplete
   domains or picking a model based on the already observed history result.
4. Read20–50actual records per candidate before adopting any new temporal benchmark.
   TempReason train-L2 only; ChronoQA, if no official train split exists, first50records
   explicitly marked exposed development audit. Pin source revisions, metadata/rights,
   raw byte hashes and split/evaluator semantics. Bounded metadata/train-prefix downloads
   only, no test files, third-party code execution, paid judges or full large corpora.
   Fact intervals, publication dates and document valid time remain distinct.
5. Long-query retrospective diagnostic, separate from the main external confirmation:
   history queries with fixed cached tuned-hybrid head100 and tuned CE weights. Select
   by SHA256(seed1729,query ID),24queries with >=128CE tokens and8short controls, no
   outcome-based selection. Compare query head128 vs head64+tail64 using identical pair384
   and document token budget, direct token IDs and original special tokens. Original
   longest_first cached scores are descriptive. Primary head-tail minus head on24long
   queries,95%group bootstrap2000/1729, exploratory; no tuning of frozen external policy.
   GPU cap10minutes, serialize after API; no broad causal/generalization/novelty claim.
6. Consolidate only verified measurements into thesis/report; retain negative results
   and explicit data gates. Public-domain means are not pooled confidence intervals.

Every meaningful completed point gets a separate commit. Profile/API/continuation use
distinct roots and no simultaneous GPU workers. Publish terminal failures honestly.
