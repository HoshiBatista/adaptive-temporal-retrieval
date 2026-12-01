# VAR component diagnosis — Company training internal-dev only

Retrospective exploratory diagnosis of already observed train190/184groups, not fresh
confirmation. Freeze config `var_components_cuda_v1.json` before new component outcomes.
No fitting, threshold/alpha selection, validation/transfer/test inference or model adoption.
All previously observed transfer outcomes remain fixed and are not tuning targets.
Source/weights/candidate/reference/feature hashes are checked. Published qrels unchanged.

First use cached R3 VARalpha0.25/1.0 ranks and pre-deep features for descriptive error
slices: query explicit-date presence, selected-family members<=10/11–20/>20, hybrid margin
<=0.1/>0.1, candidate judged-positive coverage and selected-family mixed judgments.
Gold-derived slices are diagnostic only and forbidden as inference-time router features.
Missing judgments are not proven negatives. Source-record purity is not true version gold.
Save worst5 gains/losses by delta then query-ID; retain text only in ignored local cases.
Date mentions/overlap do not establish valid-time applicability or factual correctness.
No subgroup significance or temporal-accuracy claim from post-hoc slices.

Then score frozen R3 on all first100 candidates of each training dev query once on CUDA.
Reuse identical full-head logits across all component arms to avoid batch/cost confounding:
fast; global CE; family-restricted CE (alpha1); global fused(alpha0.25); family fused
(alpha0.25); family fast-only(alpha0). Families retain tau0.5/top100/touch10/min2.
All selected family members are scored for component contrasts; no extra CE inference
for controls. Family-only measured timings from the earlier run are separate; this
all-head ablation is not a selective-latency measurement.

Primary paired contrasts:
1. fusion: family fused minus family CE;
2. family constraint: family CE minus global CE, identical logits/ties/pool, preserving
   family rank positions versus unrestricted head reranking;
3. CE signal: family fused minus family fused with logits randomly reassigned **within**
   each selected family. Fifty fixed hash-seeded label-free permutations per query;
   compare against their per-query mean. This is a finite Monte Carlo negative control,
   not a formal exact permutation p-value or a deployable method.

Group-bootstrap seed1729/5000 draws;95% and Bonferroni98.3333% across three exploratory
contrasts. No confirmatory generalization claim from reused dev. Fast-only must preserve
ranks exactly. Compare independent-family cached rankings and old full-CE metrics against
new full-head scoring; report any parity mismatch instead of hiding it. Global fused is
secondary: it changes both normalization scope and ordering constraints relative to family
fused, and must not be presented as a clean one-factor comparison.

Persist all arms/logits/shuffled heads before metrics. Export aggregates, hashes and
ID-only examples; benchmark text, per-query ranks and weights stay ignored. This task
does not launch the later multi-fold R2b/R3 training needed for independent router targets.
