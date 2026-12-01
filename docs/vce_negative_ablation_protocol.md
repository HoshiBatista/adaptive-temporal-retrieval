# VCE-A1 — Matched negative-policy study (declared before training)

Motivation: VCE-D1 found a negative alpha0.25 retrieval delta on internal dev
while record-pool gains were inconclusive. This experiment separates negative
roles instead of adding another tuned model to validation.

## Fixed design

[Configuration](../configs/experiments/vce_negative_ablation_cuda_v1.json), SHA256
`d7be259d733ce697c8c67ea425baf3af7bef90a9b1d4ecc3d4e9420d792abb92`.
Same CUDA R3 epoch2 initialization, frozen R2b candidates, family tau0.5,
depth100/touch10/min-size2 and alphas0.25/1.0. No new held-out input is opened.

Dry training-only support audit found1318 published positive pairs from717
fit queries, excluding all190 internal-dev queries and every validation/test
query. Every positive supports three distinct real same-family siblings,
three date-only variants and three duration-only variants. All arms use that
identical ordered positive support and one epoch,16 groups/batch,4 passages/
group,83 steps, LR1e-5,0.01 decay,10% warmup and the same seeded batch order.

| Arm | Three negative passages per group |
| --- | --- |
| real_only (control) | Three distinct real same-family non-positive texts |
| date_only | Three one-calendar-component edits of the positive |
| duration_only | Three one-duration-value edits of the positive |
| mixed | First real sibling + first date edit + first duration edit |

Calendar sources are explicit Korean1900–2099 year/month/day or ISOday spans;
all edited dates must remain valid calendars. Supported durations are month-
durations, weeks, hours, short years and explicitly suffixed day-durations.
Unknown-year calendar days and ambiguous bare day units are not durations.
Percentages are not changed. Every synthetic edit changes one number only,
keeps other wording/numbers and is excluded if it equals any normalized real
corpus text. Alias filtering uses shared unlabeled corpus text, not held-out
labels. Real siblings are also deduplicated and exclude positive aliases.

These are weak negative assumptions: modifying a date/duration does not prove
irrelevance to an arbitrary query. No synthetic gold judgments are created.
The legacy generator is unchanged. This common-support/width4 study differs
from legacy VCE's4263 groups/width8 and cannot isolate effects against that
older run without the support/budget caveat.

## Endpoints and execution

Internal dev stays the same190 training queries, grouped bootstrap2000 draws
at seed1729. Primary family: date_only, duration_only and mixed minus real_only
VAR nDCG10 at fixed alpha0.25. Report95% and Bonferroni98.3333% intervals for
these three contrasts. Harm requires the corrected interval entirely below0.
Keep all outcomes; no alpha, checkpoint or policy is selected on validation.

Secondary: pool nDCG/success1, VAR-alpha1, Recall10/100 and descriptive means
versus the frozen R3 control. No secondary replaces the primary. All runs start
from the same verified R3 file, use FP32/TF32-off CUDA and execute sequentially.
Per-arm predictions are saved before qrel evaluation. Quality does not stop
or modify later training arms. Only a technical failure stops execution.

This is repeated-use training-development analysis, not independent confirmation.
T1/F1 remain paused. Artifacts/weights/text/ranks remain local; public output
contains configs, counts, hashes, means, intervals and resource profiles only.
