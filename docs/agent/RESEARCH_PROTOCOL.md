# Research protocol — Adaptive Semantic–Temporal Reranking (ASTR)

**Current note,2026-12-19:** the milestone status paragraph below is historical.
FC test447 and independent NC13 TEMPO evaluation have completed; tuning transfer is
negative on the latter, with language/domain/protocol confounded. NC14 measured actual
matched CE counts; NC15/NC16 did not establish new policy gains. Confirmatory NI and
native applicability remain open. Read CURRENT_STATUS.md and the per-run reports for
verified current scope; do not treat the early "pending" statements as active jobs.

**Status:** M0–M3, utility pilots, grouped-OOF logistic routing and frozen development validation are measured.
Measured validation-subset results are in [`docs/m1_bm25_report.md`](../m1_bm25_report.md);
M4.26 final-test results exist with an inconclusive primary interval; official whole-benchmark scores remain unmeasured. Observed schema and limitations are recorded in
[`docs/dataset_card.md`](../dataset_card.md); initial metric decisions are in
[`docs/benchmark_protocol.md`](../benchmark_protocol.md). In particular, Company Policies
has no explicit event-time fields, 47 unparseable document insertion strings and 1,253
later-inserted positive documents. Do not assume clean validity intervals or enforce a
known-at filter against unchanged qrels without a separate documented experiment.
M2's [dense/hybrid report](../m2_retrieval_report.md) retains the fixed validation selection,
reports paired deltas including regressions and tests insertion metadata only. M3 adds a
fixed cross-encoder on frozen candidates and measured incremental cost; see the
[M3 report](../m3_reranker_report.md). Frozen train500 routing on all 495 development validation queries regresses against hybrid:
0.190746 versus 0.198972 nDCG@10, paired group interval below zero. No validation
refit/threshold tuning; see [validation report](../m4_router_validation_report.md). The set
includes prior model-selection validation100. Final test, valid-time applicability and
broad independent transfer evaluation remain pending; M4.27 adds a small TEMPO Iota technical smoke.

## 1. Primary research question

Can a learned router that uses query-time and initial retrieval signals achieve a better retrieval quality–compute trade-off than fixed neural reranking for an evolving knowledge base?

Two related questions:

- Do temporal features improve retrieval compared with semantic-only rankers?
- Can a cheap decision policy identify requests where deep reranking adds meaningful nDCG/Recall gains?

Null hypothesis: routing does **not** outperform a simple fixed policy at matched cost/quality. Negative findings are acceptable if documented.

## 2. Dataset inventory (verify before use)

| Source | Intended role | What must be checked before relying on it |
|---|---|---|
| [TimelyRAG / TimelyQABench](https://github.com/kaist-dmlab/TimelyRAG) | Primary training and evaluation of time-aware retrieval | Official splits, relevance judgments, queries grouped by ID, event vs ingestion timestamps, dataset license, reference scripts |
| [TEMPO](https://github.com/tempo-bench/Tempo) | Optional independent/transfer evaluation for challenging temporal retrieval | Download access, exact corpus/query schema, license, golden passages/steps, metric definitions, model/LLM judge dependencies |
| [TimelyRAG paper](https://aclanthology.org/2026.findings-emnlp.398/) | Related work / method comparison | Compare on same data/eval; historical published scores alone are not apples-to-apples baselines |

**Never assume a dataset is public-domain or commercially usable just because it is on GitHub.** Confirm terms before redistributing records or weights. Keep raw datasets outside source control.

### M0 data audit output

Write `docs/dataset_card.md` (or update the existing file) with:
- source, URL, download date, source commit/revision, checksum, licensing notes;
- data sizes verified by counting records and files;
- **observed** field names and types, timestamps/time zones and missing-value rates;
- query and document IDs, relevance grading and whether labels support document or passage retrieval;
- split policy, duplicate overlap/temporal adjacency risks;
- sample record structure with personal/sensitive content removed;
- expected memory/disk requirements for the chosen subset.

Do not silently convert event time to publication time or infer missing `valid_until` dates without documenting assumptions.

## 3. Initial experiment sequence

| ID | System | Trained? | Mandatory? |
|---|---|---|---|
| B0 | Dataset-provided reference scoring and metric smoke tests | No | Yes |
| B1 | BM25 sparse retrieval | No | Yes |
| B2 | Compact dense embeddings + vector similarity | No / optional fine-tune | Yes |
| B3 | Hybrid sparse+dense fusion | No | Yes |
| B4 | Explicit temporal filtering / feature boost | No | Yes |
| B5 | Fixed deep cross-encoder rerank over top-K | Optional | Yes after B1–B4 |
| B6 | Official TimelyRAG method | Depends on implementation | Reproduce when feasible; report parity gaps |
| A1 | Rule-based adaptive route | No | Yes |
| A2 | Learned route: logistic regression or CatBoost | Yes | Main contribution |
| A3 | Ablations of time features, uncertainty, version diversity and router inputs | Yes | Yes |

Start on a small deterministic query/corpus subset. Do not report subset metrics as official whole-benchmark scores. Never perform train-time selection using the final test set.

## 4. Offline router target construction

For each **training** query, evaluate a frozen fast system and the frozen deep reranker on the same candidate pool. Let:

- `gain = metric(deep_ranking, gold_train_qrels) - metric(fast_ranking, gold_train_qrels)`;
- `extra_cost = measured_deep_latency - fast_latency` (with a documented profiling protocol);
- a candidate training target be `gain > lambda * extra_cost`, where `lambda` is selected only on training/validation folds.

**Critical:** such targets may depend on gold judgments and post-hoc deep scores **during offline training**. **Online inference router features must depend exclusively on raw query/candidate metadata and fast-stage signals**. Do not include `gain`, `deep score`, gold grade, correct rank, or future version data as inference features.

Use out-of-fold model predictions for any learned feature or preselection model that could otherwise memorize training labels. Build route targets only within the proper split. Cache all per-query fast and deep outputs with versioned manifests.

## 5. Temporal relevance safeguards

- Differentiate requested **valid-at/event time** from **known-at/ingestion time** when defined. These may be two distinct axes.
- Specify whether boundary intervals are `[valid_from, valid_until)` or another convention, and test both endpoints.
- Maintain stable doc version IDs and preserve earlier revisions.
- For multi-period queries, evaluate whether each period is covered; do not merge evidence as if all periods were simultaneous.
- For missing time metadata, represent `unknown`, not an inferred true label.
- Check whether the benchmark's “positive documents” actually validate temporal applicability rather than just topical relevance.

## 6. Split and leakage policy

- Prefer benchmark-author splits if they suit the task. Otherwise split by **query/group**, not by random query–document row.
- Audit repeated question templates, duplicated content, same version chains and nearly identical revisions across train/test.
- If testing historical knowledge, enforce `published_at <= query_known_at` when the task models information available *at that time* (unless benchmark intentionally defines retrospectively known effective dates).
- Use a single held-out test set exactly once for the final model comparison; iterate on train/validation.
- Feature design, threshold selection, reranker top-K and router budget are fixed before final test evaluation.

## 7. Metrics and reporting

**Retrieval:** nDCG@10, Recall@K (define positive grades), MRR where relevant. Group by query, not by pair. Include temporal-hard-query slices, if identifiable without manual gold creation.

**Routing:** achieved nDCG vs mean reranker cost and p50/p95 latency, percentage routed to deep path, recall of queries that genuinely gain from deep reranking (diagnostic only). Include quality–budget curves.

**Operations:** corpus indexing duration, storage size, peak VRAM, p95 under fixed concurrency, request failures, throughput, and model memory footprints. Separate ingestion time, query runtime, and optional generation.

**Statistics:** per-query paired deltas; bootstrap 95% confidence intervals; same random seeds, hardware and corpus/index settings whenever possible.

**Results policy:** use `TBD` until measured. Save exact configs, package/model versions, source revisions, qrel definitions, query identifiers, random seeds, hardware descriptions and raw per-query outputs. No cherry-picking impressive cases.

## 8. Ablation questions

1. Does temporal metadata help without the learned router?
2. Does BM25+dense agreement predict reranker usefulness?
3. How much does version diversity contribute?
4. Can a simple threshold compete with CatBoost?
5. Does the route policy transfer between domains?
6. Are efficiency gains preserved when measured as **real p95 latency** rather than model FLOPs?

## 9. Failure / fallback criteria

- If dataset access or labels do not support the proposal: preserve the audit and revise the research question with the thesis owner before engineering an invented replacement dataset.
- If the learned router does not beat a simple policy: report negative results; focus on the independently evaluated semantic–temporal retrieval method and error taxonomy.
- If the temporal features are not reliable: use an explicit metadata coverage report and ablate them; never infer ground-truth validity silently.
- If remote APIs/LLM judges are unavailable: use reproducible document-level retrieval metrics; do not fabricate answer-quality outcomes.

## M3 measured development result and routing gate

The fixed MiniLM cross-encoder on frozen hybrid validation100 candidates regresses in
mean nDCG@10 (0.207685 → 0.109982), with 7 gains/33 regressions and ~150 ms incremental
rerank cost. Preserve this negative baseline. The multilingual backbone alone does not
establish Korean relevance quality; Korean was absent from documented supervised mMARCO
languages. The separately pinned Korean BGE follow-up on identical candidates reaches
0.163721, still below hybrid, with 11 gains/28 regressions and ~1.15 s mean incremental
cost. Both negative always-deep comparisons are retained. The resulting first train-only
utility pilot is measured below; no learned policy has been fitted yet. These validation
outcomes are never router-training labels. Score caching and allocator/stage telemetry do not establish live pipeline p95,
concurrent model residency or service throughput. See [M3 report](../m3_reranker_report.md).

The [Korean follow-up report](../m3_korean_reranker_report.md) documents paired comparisons,
exact-score replay, model-specific tokenizers and the undisclosed fine-tuning-data caveat.
No independent benchmark-decontamination claim is made. No further model/weight sweep,
final test or routing features derived from these deep outcomes were introduced.

## First M4 train-only pilot measured

The predeclared 100-query train pilot now has checkpointed pre-deep features and separate
outcome/cost targets, with exact-score/feature replay. Its 15 positive gains are not a
held-out routing result. Untrained rules/random budgets are descriptive controls; an
outcome-aware upper bound is explicitly non-deployable. Cost penalties use incremental
rerank seconds directly; modeled stage sums do not establish live pipeline latency.
See [pilot report](../m4_train_pilot_report.md). Next use a larger predeclared train sample
with grouped out-of-fold feature preprocessing/model fitting before comparing on validation.
Do not treat earlier validation outcomes or query/document IDs as router input features.

## First learned router: train500 grouped OOF

The predeclared 500-query collection uses the clean committed collector `30945ff` while
router development has a separate source snapshot. Loader checks pins/hashes/canonical
train groups and outcomes; no held-out labels enter training. Five group folds independently
fit median imputation, missing indicators, scaling and balanced logistic regression (C=1).
No hyperparameter/threshold search occurs. Full/no-explicit-temporal feature sets and
0/0.01/0.05 penalties are predeclared sensitivity variants, with full/0/10%-query-cap primary.

Quota decisions are ranked within the held-out fold, not globally across OOF scores:
other fold models may have seen this fold's labels. Controls have identical fold query
caps, not exact time budgets. Cached JSON inference excludes outcomes/IDs; safe parameter
states reproduce sklearn predictions without pickle. Raw gain/cost remains offline only.

Primary OOF nDCG@10 0.198929 versus hybrid 0.197016 and agreement-budget 0.204155 gives
no established gain; all primary paired group intervals contain zero. Group bootstraps
condition on fixed OOF predictions and do not refit. AUC is secondary and scores are not
calibrated probabilities. Original negative results/secondary regressions are preserved.
An all-500-selected-train primary model is saved for future validation, not evaluated on
its own training predictions as OOF. Next freeze the learned/control policies for validation;
final test remains untouched. See [report](../m4_router_groupcv_report.md).


## M4.2: Conservative rank blending after negative development validation

This hypothesis was explicitly motivated by earlier validation failures, not independent
confirmation. Fix reciprocal offset60 and weights0/.05/.10/.20/.30 before experiments;
select each held-out fold's weight from other **training** groups only. Freeze the final
all-train weight before validation access. Zero preserves fast, any positive weight
requires the full expensive pool. Keep raw score scale out of rank fusion.

Grouped OOF0.196354 versus fast0.197016 and validation .20-blend0.196351 versus fast0.198972
do not establish an improvement. The old logistic routes + blend reach0.199371, but this
is secondary, inconclusive against fast, and not retrained for the changed utility.
Do not silently reuse old raw-deep gain labels to claim a newly trained blended router.
Future fitting must derive targets on train only and select blend weights within folds.

No/some/all positive-pool coverage is211/147/142 (train500),211/152/132 (validation495).
Within-pool qrel oracle ceilings are offline diagnostics, never inference features or
published-system results. Unjudged zero grades do not establish irrelevance; illustrative
manual case observations are not new gold labels or validated temporal-hard groups.
Keep dataset text local and original labels unchanged. Cached stage cost sums omit
unmeasured new fusion/router overhead. Exact replay and188 CPU tests verified; see
[report](../m4_rankblend_report.md). No new neural inference or final-test evaluation.


## M4.3: Matched local native auto-alpha reference

The reviewed TimelyRAG code is pinned separately; original source/evaluation files stay
unmodified outside Git. Native auto top10 parity holds for36 synthetic cases and all1485
real query/backbone pairs, stopping original real-query execution at the first metric
boundary before its oracle. No real best-alpha outputs are generated. Candidate pools/
qrels and source heuristic coefficients remain unchanged; no fitted targets or new model.

Use native reversed NumPy argsort for this comparison. Full-qrel nDCG is primary;
reference-prefix nDCG/MAP are separately named. Generic BM25 requires an explicit native
callback before it can claim this tie policy. Comparisons with past local doc-ID ties
must expose differences. E5 uses GPU; native BM25 and cheap temporal helpers use CPU.

On validation495, native BM250.154621→0.146812 and E5 .141065→.131546 have group intervals
containing zero; hybrid .198335→.173203 has a negative group interval. Do not tune alpha
on validation to replace these findings. Two GPU runs and full cached CPU replay verify
scores/ranks/alpha/metrics. Paper whole-benchmark/BGE-M3 scores are not reproduced.

Query event extraction491/495 is heuristic finest/first-expression selection, not role-aware
validity gold. Document event times absent;47 insertion strings unknown. Source later/equal
insertions become unknown distance with neutral .5 affinity and remain candidates. Preserve
unknowns and labels; no historical known-at claim. Next audit event-role/fallback inputs on
train before further routing. Details and exact commands: [report](../m4_timelyrag_reference_report.md).

## M4.4: Train-only role audit and prospective QET intervention

The date-role parser runs on the2058 training queries only; forty source groups are
hash-selected before inspection. Dataset-wide split verification still loads all records.
No answer, qrel or expensive outcome enters role decisions. Public counts describe regex
cues, not temporal gold or accuracy. Keep original question/mention annotations ignored.

Preserve year/month resolution extents without forcing precise dates; missing years stay
unknown. Invalid longest spans do not shrink to a valid year/month. Prefer unique explicit
as-of, then policy; ambiguous/conflicting/coarse/comparative cases preserve fast ranking.
This is a heuristic anchor representation, not inferred legal applicability. No insertion
backfill, automatic current date, clamping to query insertion or evidence exclusion.

Freeze the parser/module and prospective experiment contract after train-only engineering,
before new retrieval evaluation. Next train500 ablation changes QET only, with fast/native
controls; keep candidate scores/IDs, source alpha/gates, original text/granularity helpers,
document fallback, native ties and qrels fixed. None is not equivalent to abstention in a
fallback reranker: bypass it and preserve fast. Assess native parity and paired full-qrel
quality/regressions before new validation. Do not retune the rule or a router on validation.

Audit selected267/2058 points and preserved fast1791; cached500 pools have no document
event metadata and25 unknown insertion occurrences. Exact seven-file/manifest replay,
242 source-enabled tests and metadata-only local logging are verified. No new retrieval
score, role accuracy, model fit or GPU measurement. See [report](../m4_query_time_audit_report.md).

## M4.5: Frozen train QET intervention and failed gate

Preserve the M4.4 parser/contract. QET-only override shares native kernel, query text/
granularity and document fallback; exact fast bypass on abstention. Source top100 pools
use restricted original-corpus order, explicitly distinct from full-corpus NumPy ties.
Controls fixed before outcomes: unchanged fast, native-fast ties, all-query native auto,
and native auto on the same selected queries with fast otherwise. These separate tie,
bypass and QET effects; no selection among secondary validation policies.

The train500/493-group primary role-QET0.194445 vs fast0.197016 delta−0.002570 has group
interval[−0.007591,0.001085]. The predeclared gate requires positive mean and interval lower
bound; it fails. Do not invoke validation/test or tune another query-time rule. The gain
versus all-query native is mostly bypass, while the date-only interval includes zero.
Train-text engineering makes these development diagnostics, not independent generalization.

Original unchanged auto runs privately to the first metric boundary with a gold-access
sentinel; no benchmark relevance IDs or best-alpha branch enter parity.500 native/63
explicit overrides match; all pools/Recall100 and20 non-timing replay files match.262
source-enabled CPU cases pass. Existing GPU rankings are reused, with incremental CPU
callback timing only; no new neural or service-latency claim. Details in
[report](../m4_qet_ablation_report.md). Next audit document effective-date cues on train,
separately from insertion; do not manufacture applicability gold or filter original qrels.

## M4.6: Explicit document rule-start audit

The extractor runs on deduplicated train passage text. The audit excludes text
shared with either held-out partition under the frozen normalization. Date
coverage and insertion-day agreement describe extracted statements. They supply
no applicability judgments. Preserve the frozen parser hashes and original qrels
when measuring exact policy-start matches in the train500 pools. Report match
coverage before comparing retrieval quality with hybrid.

## M4.7: Exact policy-start comparison

Use the frozen date extractors and train500 pool. With an explicit policy-day
query, promote the highest matching M4.6 representative one position when
ranked 2–20. The insertion-date control uses the same scope and swap.
Primary full-qrel nDCG@10 gain over hybrid is +0.000076, with paired group
interval [−0.001052, +0.001424]. The train gate failed. Candidate coverage
was unchanged. Keep the result as evidence about this fixed-pool intervention.

## M4.8: Candidate depth comparison

Both RRF arms use the same retriever scores at depth100 or depth300 per input
and produce 100 candidates. Report Recall@100, nDCG@10, recovered queries on
the reference zero-positive slice and queries that lose all positives. Paired
source-group resampling on train500 found an interval including zero for
Recall@100. The primary promotion gate failed. See the
[candidate coverage report](../m4_candidate_depth_report.md).

## M4.9: Fixed character-trigram lexical replacement

The training experiment replaces whitespace BM25 with NFKC/casefold character
trigrams after whitespace removal. Both inputs and the fused output retain
top100. RRF offset and BM25 parameters follow the existing baseline. Keep
the scalar Recall@100 and nDCG results, displaced positives and the
original zero-positive slice. The character lexical replacement failed the
predeclared positive Recall@100 lower-bound gate. See the
[character retrieval report](../m4_character_retrieval_report.md).

## M4.10: Protected-prefix candidate union

Keep the first50 hybrid candidates, then fill to100 with distinct character
candidates and baseline fallback. Pin both input rankings before evaluating.
The Recall100 training interval included zero. Protected prefix metrics are
equal by construction. Record rescued queries, lost-all queries and displaced
positives. See the [report](../m4_candidate_union_report.md).

## M4.11–M4.12: Weak pairs and grouped learned reranking

Published positives and unjudged candidate pairs have different supervision
status. Remove own-positive normalized text aliases from weak sampling.
Fit scalers and models inside query-group folds and evaluate all held queries,
including those with no retrieved positive. The first top-ranked weak sampler
and logistic feature model strongly regressed. Preserve the result and test
rank-stratified sampling as a new training intervention. See the
[report](../m4_pair_training_report.md).

## M4.13: Controlled rank-stratified weak sampling

Fix one admissible weak example per25-rank band using deterministic hashes.
Hold model, features, grouped folds and fitting eligibility fixed. The new
sampler recovered OOF nDCG but did not pass the gate versus hybrid. Reproduce
the old control and inspect fitting class-conditional feature means when
diagnosing sampling bias. See [report](../m4_stratified_pair_report.md).

## M4.14: Controlled pair-feature ablations

Keep sampler, groups and fitting labels fixed when removing text or
retrieval features. Fit each scaler within the training fold. Both
retrieval coefficients were positive, explaining baseline-order preservation.
Text-only quality regressed. Keep this scope when interpreting the result
and avoid attributing the full model's near-baseline quality to lexical
similarities alone. See [report](../m4_pair_feature_ablation_report.md).

## M4.15: Explicit policy-date pair features

Use frozen query and document parsers, audited document representatives and
separate availability/exact-match features. Train scalers and models within
the grouped folds. The temporal learner has a positive matched-control
interval on train and an inconclusive primary comparison with hybrid.
Preserve coverage limits, prior training-text engineering and repeated
comparisons when interpreting this secondary signal.
See [report](../m4_temporal_pair_report.md).

## M4.16: Joint temporal permutation control

A fixed label-independent within-query permutation moves availability and
match together, preserving their joint counts. Refit under the same folds.
The actual-minus-shuffled interval is borderline positive on train. Interpret
it conditional on one permutation, repeated development comparisons and
restricted document scope. Match-only shuffling with availability fixed is
a separate narrower intervention. See [report](../m4_temporal_shuffle_report.md).

## M4.17: Match-only temporal permutation

Preserve availability at its original candidate. Shuffle exact-match
values only within known-date rows. Three seeds fixed before outcomes
support individual paired comparisons and a clearly labeled mean-control
metric diagnostic. Neither three controls nor their bootstrap intervals
form a full permutation test. The actual model's hybrid comparison remains
inconclusive. See [report](../m4_match_shuffle_report.md).

## M4.18: Availability-only temporal ablation

Physically remove equality from the feature matrix before fitting the
scaler/model or predicting held groups. Verify the five-column model
contract and unchanged fitting sets. Both marginal feature comparisons
have intervals including zero on train. Audit document-scope sensitivity
before generalization checks. See [report](../m4_availability_ablation_report.md).

## M4.19: Document scope sensitivity

Apply frozen date extraction to the shared unlabeled corpus and record
coverage before fitting. Corpus text can include documents associated
with held-out records, while evaluation and supervision stay on train.
Full-corpus scope gave lower training quality than the restricted
representatives. Keep this sensitivity visible and define subsequent
inference scope independently of training-score selection.
See [report](../m4_document_scope_report.md).

## M4.20: Prospective remaining-train group confirmation

Freeze models fitted on train500 and select remaining training groups before
observing retrieval outcomes. Exclude groups intersecting the fitting IDs
and recorded manual-query samples. Use the full shared-corpus inference
policy. M4.20 has positive paired nDCG intervals versus hybrid and the
non-temporal model. Retain training-text/parser-development and residual
semantic-overlap caveats. Freeze exact model states for validation.
See [report](../m4_confirmation_report.md).

## M4.21: Frozen pair validation

Verify exact saved model states, training IDs, original candidate pools
and date-parser pins before validation scoring. Temporal-model validation
did not establish a hybrid quality gain, and Recall10 regressed.
Retain this outcome beside positive remaining-train confirmation. A new
gate motivated by validation failures requires a separately predeclared
training experiment and explicit development provenance.
See [report](../m4_frozen_pair_validation_report.md).

## M4.22: Validation-motivated explicit-date gate

Declare one query/known-candidate date rule before calculating gated quality.
Use training outcomes with separate OOF and frozen-model cohort labels.
Gate features exclude judgments and realized model outcomes. Counts refer
to cheap linear-scorer calls; measure runtime before claiming speedups.
Further validation is development transfer of a validation-motivated rule.
See [report](../m4_date_gate_report.md).

## M4.23: Fixed-gate development transfer and actual callback timing

Preserve the M4.22 rule and exact M4.20 weights. Check original source pools,
parser pins and always-score parity before accepting results. Save predictions
before reading evaluation outcomes. Closed gates skip pair features/scoring.
Validation nDCG point gain over hybrid is inconclusive; Recall10 stays lower.
Treat this as validation-motivated development evidence, with unadjusted fixed-
prediction bootstrap intervals. CPU callback timing excludes retrieval/cache
build; it does not establish neural reranker or service throughput gains.
See [report](../m4_date_gate_validation_report.md). Final test stays closed.

## M4.24: Retrospective train-group robustness

Keep OOF train500 and frozen remaining-training cohorts separate. Verify source
hashes and train-only membership before influence diagnostics. Fixed group-hash
buckets partition existing predictions without refitting. Outcome-based removal
of top positive groups is a sensitivity diagnostic, never a routing rule or
production exclusion. Compare random routing at the exact query call count;
its policy-draw range is distinct from a group-bootstrap interval. Preserve
train500 fragility alongside remaining-train robustness and earlier validation
limitations. No new inference, validation or test evaluation is performed.
See [report](../m4_gate_robustness_report.md).

## M4.25: Frozen final protocol and live train smoke

The immutable comparison specification pins candidate generation, exact
weights/parsers/gate, primary contrast, secondary metrics and timing boundaries.
Validate its SHA and inference-module pins before collection. Train smoke selects
whole remaining-training groups by an outcome-free hash and verifies prior rank
parity after saving predictions. Independently rerun GPU/CPU retrieval per method;
rotate execution order and separate startup/cache builds from request timings.
Preserve the smoke's negative quality result and small full-request time delta.
Final test remains unevaluated. Any subsequent test collector must use all447
queries and fixed fitting-group separation without post-outcome tuning.
See [protocol](../m4_final_comparison_protocol.md) and [report](../m4_live_gate_report.md).

## M4.26: Frozen final-test evaluation and reuse boundary

All447 test queries/435 groups were evaluated under the unchanged M4.25
protocol with canonical fit-ID verification, group separation and predictions
saved before metrics. Primary gated-minus-hybrid nDCG interval includes zero;
the predeclared success criterion is not met. Retain always-temporal and recall
secondary outcomes without changing the primary. Two full GPU collections
match exact ranks/quality; both runtime profiles remain visible. This is
reproduction of one fixed test, not a new independent sample.

Test outcomes are now observed. Do not select new models/rules/thresholds with
these outcomes and describe the same test as unseen. Preserve its negative/
inconclusive conclusion. Further independent transfer requires auditing TEMPO
availability, schema, license, splits and relevance/judge protocol first.
See [report](../m4_final_gate_test_report.md). No expensive-reranker advantage
or end-to-end speed advantage over hybrid is established.

## M4.27: TEMPO Iota audit and zero-shot coverage boundary

Pin code/data revisions, file checksums and declared dataset license. Distinguish
HF domain splits from train/validation/test and parent steps rows from nested
retrieval steps. Iota has10 main queries,10372 documents and32 nested plan steps.
There are no native document validity/publication/ingestion fields. Keep raw
text/reference code local. Do not execute the downloaded vendor-heavy evaluator
or silently assume its BM25/checkpoint matches our local baseline.

Full-corpus primary inference retains published negatives and excludes all
judgment/guide annotations from routes/features. Apply the reference negative-ID
mask only as a separately labeled offline BM25 diagnostic after predictions.
Ordinary qrel nDCG/recall are distinct from unexecuted LLM-judge temporal metrics.
The frozen Korean policy-day extractor has0 query/document coverage and the gate
bypasses all10 queries. Preserve this transfer failure mode, not an adaptive gain.
This small observed domain is development data for any subsequent changed method;
reserve a different domain and predeclare its evaluation before new fitting.
See [card](../tempo_data_card.md) and [report](../m4_tempo_iota_report.md).

## M4.28: English cue coverage without silently changing the time task

Use observed Iota as development. Reserve Law at the pinned dataset revision
before query/annotation/outcome access; domain reservation still requires an
overlap audit before independence claims. New text-only diagnostics separate
lexical temporal cues, full/yearless/ambiguous/invalid calendar mentions and
policy-word co-occurrence. They select no target or document validity and
must not silently replace the frozen Korean model's known-start features.

Save all text-only features before annotation cross-tabs. Published guidance
is descriptive, never an inference feature; the ten all-positive examples
support no classifier accuracy claim. Cached hybrid IDs are pre-deep evidence,
not realized expensive outcomes. No ranking/quality/model fitting occurs.
Law feature coverage and overlap checks must be fixed before opening it;
any changed routing policy needs a separate quality/cost evaluation.
See [report](../m4_english_time_audit_report.md).

## CUDA reconstruction of the pending Mac training queue — 2026-12-01

Missing ignored Mac R2b/R3 checkpoints are reconstructed on the reference GPU
at the user's request. Keep original MPS configs/artifacts; new configs change
only device and dependency output paths. Record new hashes, FP32/TF32 settings,
actual device/memory and source/config identity. Do not claim cross-device
weight equality. Compare CUDA ablations against a freshly trained CUDA A0.
Keep selection on internal dev and retain all failures/results. T1/F1 stay
paused; historical M4.26 test exposure remains part of any later test provenance.
The queue is now verified complete: all9 jobs, checkpoint hashes and dependency
summaries pass; A0 matches full CUDA R2b epoch1. Export only aggregate metadata.
R3 still regresses versus fast. VCE pool gains do not establish end-to-end
utility; its alpha0.25 development score falls. A1/A3 primary dense ablations
are harmful after correction, A2/A4 inconclusive. Keep Mac results and all
CUDA negatives. See [execution record](../cuda_pending_runs_20261201.md).

## VCE-D1 paired development diagnosis

Freeze the exact CUDA weights, candidates, family settings and original alphas
before collecting paired internal-dev predictions. Save both models' outputs
before evaluating qrels and require parity with the original aggregate means.
Primary VCE-minus-R3 VAR-alpha0.25 is negative with a wholly negative group
interval. Pool gains remain inconclusive. Keep exploratory source-record/rank
counts explicitly post-hoc and do not call source records gold version chains.
No model training, validation or transfer/test inference occurs. New negative-
policy experiments require a separate train-only declaration.
See [report](../vce_diagnostic_report.md).

## VCE-A1 matched-support negative-policy study

Fix common positive support and negative count before training:1318 positives,
717 fit queries, four policies, three negatives each, one epoch/83 steps from
the same CUDA R3 state. Calendar edits and duration-pattern edits remain weak
synthetic negatives, never new temporal gold labels. Exclude real-text aliases;
preserve legacy generators and all original datasets. Group selection and
training use fit labels only. Save predictions before per-arm development metrics.

Three primary alpha0.25 VAR nDCG contrasts use Bonferroni98.3333% intervals.
Only date-only versus real-only is negative at that threshold. Duration/mixed
are inconclusive; secondary pool effects do not change primary decisions.
Keep the20000-draw sensitivity separate and explicitly post-hoc. No new VCE
checkpoint is adopted. The matched support/width differs from legacy VCE and
cannot establish its full causal failure mechanism. No held-out inference.
See [protocol](../vce_negative_ablation_protocol.md) and [report](../vce_negative_ablation_report.md).


### Frozen CUDA follow-up, 2026-12-01

See `../combined_cuda_protocol.md`: preserve original v1 arms, add fixed R3 family
VAR alpha0.25 and Company-trained family router, random and simple density controls.
Commit/push the protocol and source before T1 inference. No refit on transfer domains;
Company validation is reused development evidence. Three-domain correction is within
each predeclared comparison family, not global across all hypotheses. Procedure seeds
also alter internal-dev/mining; do not claim optimization-only variance. Full request
latency runs last at concurrency1 with true selective CE skipping. New F1 remains paused;
historical M4.26 test447 outcomes cannot be treated as unseen.


### Retrospective VAR component diagnosis, 2026-12-01

`../var_components_protocol.md` uses only reused Company train internal-dev190.
Full-head CE logits are held constant across family/global/pure/fused controls;
50 fixed within-family shuffles form a finite Monte Carlo negative control.
The three exploratory contrasts have grouped95%/Bonferroni98.3333% intervals;
none establishes fresh generalization. Gold-derived opportunity slices (candidate
coverage, mixed judgments) may only diagnose errors, never enter online routing.
Global fusion's higher train point mean is not a new selected deployment method.
No new validation/transfer/test inference or model training. Secondary recall is
computed by CPU replay from saved predictions, with unchanged top100 membership.


### N1 nested train-only router training

See `../router_nested_protocol.md`. Reserve408 train queries by existing groups from
all1650-target inner fits and router/cost/threshold fitting. Plain router CV over OOF
base rows is not a substitute for this exclusion: its fit targets could depend on
models trained with evaluation-fold labels. Use fresh base initializers and fixed3/2
epochs. Router decisions and parameters freeze before outer CE inference. Primary
utility-minus-random and utility-minus-density contrasts across two deep arms receive
Bonferroni98.75% intervals; secondary feature/budget/cost controls stay exploratory.
Cost targets are offline only; inference remains pre-deep. Historical train exposure,
inner60% versus outer80% base-fit shift and lack of new complete-request timing are
explicit. No new validation/test/transfer scoring and no held-out winner selection.
