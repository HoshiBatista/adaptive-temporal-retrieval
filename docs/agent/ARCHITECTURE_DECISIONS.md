# Architecture constraints and decision log

### 2026-12-10 — bounded external research BM25 index

NC9 external experiments use SQLite FTS5's existing disk-backed BM25 with English
Porter/unicode61 tokenization, not a new search implementation. The host has15GiB RAM;
the new753705document corpus makes a Python token/dict index an unnecessary memory
risk alongside training. Experimental index files stay ignored, no service schema or
backend changes. FTS5 parameters differ from official TEMPO Lucene; disclose this and
never call the run an official BM25 reproduction. Neural arms preserve raw text and
existing pinned encoders. Contract tests check stemming, tie/tail policy and safe query
binding. See docs/nc9_external_protocol.md and https://www.sqlite.org/fts5.html.

This document records **planned architectural boundaries**, not implementations. Agents must inspect the repository before asserting any component exists.

## Core design principles

1. **Retrieval quality is independent of generation quality.** Evaluate ranked evidence without requiring an LLM API.
2. **Time is a first-class query constraint**, not just a recency boost.
3. **Provenance survives every transformation:** corpus document ID → version ID → passage/chunk ID → retrieved evidence → saved answer reference.
4. **Fast path and deep path share candidates and metadata.** Avoid comparing different candidate pools unless that is the explicitly studied variable.
5. **Optimize only after measuring.** Build a CPU-friendly baseline before adding a Rust gateway, GPU reranking, async pipelines or a web dashboard.
6. **Degrade gracefully.** If timestamps are missing, return unknown applicability; if a reranker is offline, use the fast path; if answer generation is disabled, still return ranked evidence.

## Logical components (planned)

```text
Versioned source documents
         |
  Data loader / metadata normalizer
         |
 [Document + version + passage IDs]
         |
 +-------+---------------+
 |                       |
BM25 index             Vector index
 |                       |
 +----- hybrid retrieval-+
                |
     fast semantic-temporal features
                |
       lightweight route policy
             /        \
        fast path    deep reranker
             \        /
       ordered evidence + citations
                |
  optional grounded response generator
                |
 answer → cited passage references
                |
 source revision → ChangeImpact review flag
```

## Proposed package modules

| Module | Responsibilities | Do not put here |
|---|---|---|
| `src/temporalproof/data/` | benchmark loaders, manifests, validation | retriever training business logic |
| `src/temporalproof/temporal/` | temporal filters, validity intervals, version semantics | HTTP requests and DB side effects in pure functions |
| `src/temporalproof/retrieval/` | sparse, dense, hybrid candidate retrieval | answer generation |
| `src/temporalproof/reranking/` | fixed fast/deep rankers, features | query gold judgments at inference |
| `src/temporalproof/routing/` | route prediction, routing budgets, routing features | access to gold/qrels or post-deep inference |
| `src/temporalproof/evaluation/` | exact benchmark protocols and metrics | live user-data writes |
| `src/temporalproof/provenance/` | evidence refs and persistent mappings | irreversible rewriting of original revisions |
| `src/temporalproof/changeimpact/` | review-required notification on changed cited evidence | assertions that the original answer is false |
| `src/temporalproof/api/` | typed service routes, validation | ML experiment training loops |

Use the README's proposed structure as a **guide**; create folders only when concrete code needs them.

## Interfaces to decide before implementation

Data record (conceptual; adapt to verified benchmark):

```text
DocumentVersion {document_id, version_id, published_at?, valid_from?, valid_until?, passages[]}
Passage {passage_id, version_id, text, source_uri?, section_id?}
SearchQuery {query_id?, text, as_of?, time_range?, requested_time_mode?}
SearchHit {passage_id, version_id, fast_score, deep_score?, temporal_status, evidence_uri}
RouterDecision {path: FAST|DEEP, reason_codes[], features_version, policy_version}
SavedAnswer {answer_id, question, answer_text?, evidence_refs[], time_intent, created_at}
ChangeImpactEvent {answer_id, changed_evidence_refs[], status: REVIEW_REQUIRED|REVIEWED}
```

`valid_from`/`published_at` are optional only when unknown. Never synthesize fake values for missing dates without a policy and an audit trail. Use fixed rules for interval boundaries.

## Data and storage boundaries

- **Raw benchmarks:** immutable, gitignored, with source manifest/checksum.
- **Derived data:** versioned preprocess outputs, feature caches and candidate lists; deterministic rerun supported.
- **Metadata/product state:** PostgreSQL when persistence is necessary; use minimal test fixtures before introducing a database.
- **Vector search:** FAISS *or* pgvector for MVP, not both without evidence.
- **Lexical search:** library-based BM25 first; consider Tantivy/Rust only after a measurement.
- **Monitoring:** structured logs and request IDs first; Prometheus/Grafana for the integrated service.

## Decisions (proposed; review when new evidence arrives)

| ID | Status | Decision | Rationale | Revisit trigger |
|---|---|---|---|---|
| ADR-001 | PROVISIONAL | Python-first, CPU-testable research package | Iteration speed; baseline clarity | Measured CPU bottleneck |
| ADR-002 | PROVISIONAL | TimelyQABench primary; TEMPO external validation | Existing relevance judgments | License/schema incompatibility |
| ADR-003 | PROVISIONAL | Simple learned router before neural policy | Lower overfitting risk and cost | Measured failure at fixed routing budget |
| ADR-004 | PROVISIONAL | ChangeImpact is dependency-based review notification | Avoids need for own staleness labels | A separate validated staleness benchmark becomes available |
| ADR-005 | PROVISIONAL | Optional generator, not part of required research metrics | Prevents LLM confounders | A reliable answer QA benchmark is verified |
| ADR-006 | PROVISIONAL | Rust gateway deferred | Avoids premature complexity | Stable Python benchmark reveals a service bottleneck |

### ADR-007: Preserve raw benchmark timestamps and audit uncertainty
Date: 2026-11-26
Status: ACCEPTED for the M0 adapter

Company Policies contains 47 insertion strings outside the exact reference-format policy,
no explicit event-time fields, and positive evidence inserted after query issuance. The
typed adapter retains raw strings; parsing returns unknown for missing or malformed
values, and the audit reports malformed counts separately. It does not repair values,
derive event times, infer validity intervals or filter judgments. Unknown schema fields
fail explicitly, so a different revision/domain needs an observed-schema review. Input
errors omit source values and unknown field names. Revisit on a documented derived
normalization or an expanded benchmark adapter; raw inputs stay immutable.

### ADR-008: Separate qrel-based metrics from reference reproduction
Date: 2026-11-26
Status: ACCEPTED for initial evaluation

Binary nDCG uses ideal DCG from the full positive set; Recall uses the full positive-set
denominator. The reference normalizes nDCG using the retrieved prefix, and its best-alpha
selection uses qrels per query. Preserve reference files unchanged and label any future
reproduction separately; best-alpha is an offline diagnostic. Tests cover the missing-gold
normalization counterexample. See [`benchmark_protocol.md`](../benchmark_protocol.md).

### ADR-009: Freeze connected query groups before retrieval evaluation
Date: 2026-11-26
Status: ACCEPTED for Company Policies v1

The split joins normalized exact query text, number-masked templates, near templates
(character-trigram set Jaccard >=0.9) and any normalized exact passage shared across query
records. All associated passages participate without consulting qrels. Groups are assigned
by a seeded SHA-256 bucket rule (70/15/15 target proportions). The ID-only manifest is
recomputed and checked before evaluation; different outputs need a new version. This
controls observed query/exact-passage reuse, without claiming exhaustive semantic-family
separation. No corpus deduplication or label rewriting occurs. M1 evaluates a fixed
100-query validation selection and refuses test configs; test is reserved for later frozen
comparisons. See [`m1_bm25_report.md`](../m1_bm25_report.md).

### ADR-010: Independent CPU BM25 and file-based run manifests
Date: 2026-11-26
Status: ACCEPTED for M1

Use rank-bm25 0.2.2 with explicit default Okapi parameters and raw `str.split()` to match
the reference's sparse preprocessing, with deterministic score-descending/ID-ascending
ties. Search the entire domain, not per-query attached candidates. Save run/qrel files,
per-query metrics, reference-formula diagnostic, fixed-rule failure examples, configuration,
source/dependency hashes and timing scope. Existing outputs cannot be overwritten.
MLflow is deferred until multi-model comparisons in M2; manifests remain the portable
record even when tracking is added. Raw text/qrels remain ignored while exact data terms
are unresolved. Revisit tokenization/models on train/validation only.

### ADR-011: Optional local SQLite MLflow with immutable file evidence
Date: 2026-11-26
Status: ACCEPTED at the user's explicit request after M1

The `tracking` extra pins MLflow 3.18.0. Explicit low-level clients write to a project-local
SQLite database and file artifact store under ignored `artifacts/mlflow/`, independent
of the UI process or remote tracking environment variables. A wrapper serves that store
on loopback only with a single worker and disabled SDK/UI telemetry. MLflow owns its
schema; application persistence remains unimplemented.

BM25 tracking is opt-in and runs after evaluation/output, outside retrieval timing.
File manifests remain the portable evidence. Import validates all original output hashes,
copies an explicit artifact allowlist, preserves original Git/source/package provenance,
and records historical measurement date separately from MLflow import clock timestamps.
Finished imports are idempotent by manifest fingerprint; different historical dates are
rejected. Tracking failure leaves completed research files intact and returns an error
for explicit tracking requests. Local raw failure text is not duplicated into MLflow.
This implements the tracking previously deferred in ADR-010; no remote account or model
execution is required. See [`mlflow.md`](../mlflow.md) for actual commands and scope.

### ADR-012: Pinned offline GPU E5 and exact FAISS cosine index
Date: 2026-11-26
Status: ACCEPTED for M2 after explicit GPU-download authorization

Use multilingual-e5-small revision `614241f622f53c4eeff9890bdc4f31cfecc418b3` (MIT model
card), with checksum-verified safetensors/tokenizer assets and no remote code. The fetch
command is the sole model-download path; inference uses local files only and refuses
silent CPU fallback. Follow the author's query/passage prefixes, masked-mean pooling and
L2 normalization. Initial experiment is FP32/eager/TF32-off on one CUDA GPU, max 512 tokens.

FAISS CPU 1.16.0 IndexFlatIP provides exact cosine retrieval of normalized embeddings;
full scores are ordered by score then ID to resolve cutoff ties. Cache identity covers
corpus IDs/text, model/config/assets, encoder/cache source hashes, device, FAISS and the
environment lock hash. Cache arrays use non-pickle NumPy formats and verified checksums.
This chooses an existing index rather than writing a new search engine; an approximate
index or another precision/model requires a separately recorded experiment.

### ADR-013: Common evaluation and conservative insertion-time diagnostic
Date: 2026-11-26
Status: ACCEPTED for M2

Reuse the evaluator through a retrieval function receiving only query text, cutoff and
query insertion metadata; qrels remain exclusively in evaluation. Method IDs distinguish
BM25, dense, equal-weight RRF (offset 60) and RRF with fixed insertion-affinity bonus 0.1.
Hybrid initially fuses two top-100 lists and returns 100; the insertion variant reranks
exactly those IDs. Signed insertion gaps/after-query flags are metadata features, not
validity labels. Missing dates stay unknown and add no bonus; no hard filter or event-time
inference is introduced. Later-inserted positives and official labels stay unchanged.

Compare fixed validation IDs with paired per-query deltas/bootstrap intervals, retain
regressions and record sequential timing separately from offline embedding/index costs.
All four local MLflow entries use the same manifest format as M1. The observed dense and
time-bonus regressions are retained; no parameters are retuned to manufacture gains.
Freeze one shared candidate pool before any M3 fast/deep reranking comparison.

### ADR-014: Fixed frozen-pool cross-encoder before adaptive routing
Date: 2026-11-26
Status: ACCEPTED for M3 infrastructure; MiniLM not adopted as the deep path

Freeze the original hybrid top-100 IDs/order/scores and pin its complete source manifest.
Reject data/split/config/qrel drift or malformed candidates before model work. Extend the
common evaluator with an optional ID-aware callback so identical query texts cannot
misjoin candidate pools; no relevance labels reach retrieval/scoring callbacks. Default
warmup remains train; frozen runs explicitly select and record a development warmup ID.

Use mmarco-mMiniLMv2-L12-H384-v1@1427fd652930e4ba29e8149678df786c240d8825 as one compact
fixed baseline: six checksum-verified local assets, safetensors, no remote code, CUDA,
FP32/eager/TF32-off, max 512, batch 16. Korean is not a documented supervised mMARCO
language; report transfer limitations rather than promising Korean quality. Rank all
original pairs by raw relevance logit/ID and retain every score as immutable file evidence.

Measure synchronized incremental reranking and CPU preprocessing/forward-transfer wall
components with the encoder unloaded. Separate these from earlier fast retrieval timings;
no live end-to-end p95 or simultaneous-model VRAM claim follows. Two GPU runs produced
identical scores but worse mean quality than hybrid, with seven query-level gains and
33 regressions. Retain the negative result and MLflow evidence. Check another explicitly
Korean-capable reranker on the same pool before M4; do not train a router on validation
outcomes. See [M3 report](../m3_reranker_report.md).

### ADR-015: Explicit pinned Korean alternative in the existing reranking protocol
Date: 2026-11-26
Status: ACCEPTED for the M3 follow-up

After the negative MiniLM result, add one preselected Korean alternative,
`dragonkue/bge-reranker-v2-m3-ko@2aca5884ecac490192af9ebd86836d9073d826cd`.
The author declares Korean optimization and Apache-2.0; complete fine-tuning data is
undisclosed, so benchmark decontamination is not independently established. Treat its
quality as an experiment, not a guaranteed improvement. Keep the original negative run.

A small explicit ModelSpec registry shares the existing offline XLM-R classification
loader, scoring, checked fetch and telemetry. Config validation rejects an unsupported
model or a mismatched model/revision; the configured model selects the asset directory.
Both models use verified safetensors/local tokenizers, no remote code or extra libraries.
Expected position capacity is model-specific (514 / 8194); evaluation remains capped at
512 tokens for both. Compare identical hybrid pools/qrels and FP32/eager/TF32-off,
batch 16, concurrency 1. Model-specific tokenizers and capacity are disclosed.

No search over weights/budgets, router training, final test or data relabeling is part
of this increment. Measure the larger model's own incremental cost and allocator peaks;
separate model runs do not establish simultaneous residency or live pipeline latency.

Verified outcome: nDCG@10 0.163721 versus hybrid 0.207685 and MiniLM 0.109982;
11 gains/28 regressions against hybrid, mean incremental cost 1,148.100 ms. Replay
reproduces all scores exactly; 124 CPU tests pass. Neither model is adopted as the
always-deep path. Next: predeclared train-only utility pilot before learning a router.
See [Korean follow-up](../m3_korean_reranker_report.md).

### ADR-016: Train-only pilot with checkpointed pre-deep features
Date: 2026-11-27
Status: ACCEPTED for the first M4 increment

Predeclare 100 train queries with the existing split/hash selection, unchanged hybrid
and Korean cross-encoder, feature definitions, lambda penalties and diagnostic controls
before collecting outcomes. Do not fit a router or evaluate held-out labels yet. Save
source/group/selection/config provenance before GPU work, and checkpoint feature/fast
manifest hashes before deep inference. Keep inference features and outcome targets in
separate files; strict feature schemas reject outcome/ID columns. Train-only target
construction refuses validation/test IDs or mismatched joins/candidate coverage.

Reuse the common evaluation and frozen-pool runner. Fast latency includes pre-deep feature
extraction; deep latency is already incremental, so do not subtract fast time again.
Targets use gain > lambda * incremental seconds for fixed 0/0.01/0.05 nDCG/second penalties.
Fixed disagreement/year rules and seeded random query budgets are descriptive controls.
Outcome-aware positive-gain routing is a clearly marked offline training oracle bound,
never an inference feature or learned-policy result. Policy cost sums are modeled stage
costs, not live pipeline p95. Date/text diversity are proxies, not true version chains.

Models run sequentially. Verify encoder model collection by weak reference before loading
the reranker; a zero allocator counter is not a valid removal requirement because runtime
workspaces can persist. Retain residual allocation telemetry. Initial fast-only attempt
stopped on that overly strict check and remains untouched; subsequent runs record the
corrected guard and their own source snapshots. See [PyTorch 2.10 CUDA semantics](https://docs.pytorch.org/docs/2.10/notes/cuda.html#cublas-workspaces).

Local MLflow retains standard fast/deep evidence and an explicit allowlist of pilot
features/outcomes/config/summary/checkpoint/manifest. Raw failure text is not uploaded.
No new dependencies, training run, raw-data redistribution or held-out evaluation is
introduced. See [pilot protocol/report](../m4_train_pilot_report.md).

### ADR-017: Frozen train500 collection and fold-local logistic routing
Date: 2026-11-27
Status: ACCEPTED for the first learned-router experiment; advantage unestablished

Run a predeclared 500-query GPU collection from a clean detached `30945ff` to prevent
router development from changing the collection's source snapshot. Keep immutable data
and router provenance separate, with exact archive/split/config/code/checkpoint/group
checks on loading. The same numerical packages are retained; explicit `routing` extra
pins sklearn 1.9.1. No reranker training or new model download is introduced.

Use five shuffled GroupKFold splits, seed 1729, fold-local median imputation plus missing
indicators/empty-column preservation, scaling and balanced LBFGS logistic C=1. Fixed
full/no-explicit-temporal feature sets and penalties 0/0.01/0.05 are predeclared; primary
is full/0 at a 10% query cap. Rank quota scores only inside each held-out fold: global OOF
ranking could indirectly depend on held-out labels through other models. Decisions never
receive gold, actual rerank cost or IDs as learned features. Random/agreement controls
match query counts per fold. Outcome-derived targets remain offline train artifacts.

Store validated version-1 JSON preprocessing/linear parameters, with independent numerical
checks against sklearn, instead of pickle. A single-class fold has an explicit recorded
constant fallback. An all-selected-train primary model is saved for later validation;
only cross-fitted scores count as OOF evaluation. Group intervals condition on existing
OOF fits without refitting; stage-cost sums/CPU microbenchmarks are not live service p95.

500 queries / 493 groups produce primary nDCG@10 0.198929 with 49 deep calls versus
hybrid 0.197016 and agreement-budget 0.204155. Primary contrast intervals include zero;
there is no learned-quality superiority claim. Exact CPU model/score replay and 157 CPU
tests are verified. Retain all sensitivity results and freeze policies for validation
before considering a new method. See [report](../m4_router_groupcv_report.md).

### ADR-018: Frozen-model development validation with pre-deep decisions
Date: 2026-11-27
Status: ACCEPTED for the evaluation protocol; no superiority claim

Keep the previous train500 primary full-feature/penalty-0 JSON model fixed. Pin its
manifest/config/parameter hashes, original feature/scoring code, train IDs/groups and
retrieval settings before evaluating all 495 validation queries. A separate validation
runner never fits a model or creates validation training targets; the train-only pilot
validator remains enforced. Share only the partition-aware fast collector.

Save model/features/scores/policy decisions and hashes before deep inference. Apply a
single frozen-model whole-cohort quota, with 49/495 calls at the primary 10% cap and
matched random/agreement controls. OOF must still rank within held-out folds, since
other fold models may have seen a query's labels. A cohort quota is not an online SLA.
Maintain all predeclared sensitivity points without selecting a new primary on validation.

Treat this as development validation: the original validation100 already informed model
choices. Test remains separate. Replay decisions/metrics and group intervals, verify the
original validation100 scores/ranks/qrels, retain regressions and report modeled stage
means separately from live pipeline latency. Keep raw text/labels/weights outside Git;
local MLflow uses explicit metadata artifact lists and the existing local-store guard.

Protocol tests cover no-fit/label independence, source/group/hash guards, immutable
checkpoints, matching quotas and JSON serialization; 167 CPU tests pass. An interrupted
serialization-only attempt remains separate; only a complete verified run may provide
validation results. Complete validation495 now measures primary nDCG@10 0.190746
versus hybrid 0.198972; paired group interval is below zero. Exact CPU replay and
original validation100 GPU scores/ranks/qrels verified. Keep hybrid as the reference
and inspect failures before the next train-only experiment; test remains untouched.
See [validation report](../m4_router_validation_report.md).

### ADR-019: Rank-only conservative deep blending and fold-local weight selection
Date: 2026-11-27
Status: ACCEPTED for the cached experiment; hybrid remains reference

Diagnose candidate coverage separately from reranker permutations using immutable cached
rankings and original qrels. Unjudged zero grades are an evaluation convention, not proof
of semantic irrelevance. Textual case inspection is exploratory and remains local; no
manual gold labels are introduced. Keep insertion/valid-time distinctions explicit.

Combine hybrid and deep **ranks**, avoiding incomparable raw score scales, with fixed
reciprocal offset60. Predeclare 0/.05/.10/.20/.30; zero is exact fast bypass. Select weight
on other groups within each train fold, tie smaller, then freeze one all-train weight
before validation. Any positive blend needs all expensive candidate scores; this is a
ranking safeguard, not a cheaper neural pass. Source costs omit unmeasured new overhead.

Primary fold-selected all-query blend reaches OOF0.196354 vs fast0.197016; final .20
validation0.196351 vs fast0.198972. Both intervals include zero. A secondary unchanged
old-route transfer reaches0.199371, also inconclusive vs fast. It is not newly trained
for the changed deep utility and does not replace the predeclared primary. This design
followed negative development validation; no independent final-test claim is warranted.

Both cached executions have byte-identical outputs/manifests, 188 CPU tests pass, and
metadata/figures are logged locally with explicit exclusions for raw inspection text.
Next train-only changed-utility routing must keep weight choice inside each fold;
old raw-deep labels cannot silently stand in for the new utility. No new GPU collection
or final test is introduced here. See [report](../m4_rankblend_report.md).

### ADR-020: Reviewed upstream auto-alpha code with explicit metric/tie parity
Date: 2026-11-28
Status: ACCEPTED for local code reproduction; no default adoption or paper-score claim

Run the original reviewed/pinned temporal and metric helpers outside Git. Compile only
original numeric config assignments and unchanged free-function ASTs for parity; exclude
the pipeline, config I/O and unused neural wrapper to avoid hidden BGE-M3 downloads. Restore
absolute helper module names after import. A separate qrel-free adapter exposes automatic
alpha; the gold-dependent best-alpha branch is an offline oracle, never a real-query baseline.

Preserve native NumPy reverse-argsort ties and export full-qrel versus reference-prefix
metric columns separately. Add backward-compatible baseline enum values and refuse a
native-tie label without an explicit callback, rather than misreport ordinary BM25 ties.
E5 runs on CUDA using existing verified assets/cache. BM25 is code reproduction on local
queries; E5/hybrid are retriever-agnostic transfers. No whole-paper/backbone equality claim.

Two GPU runs preserve score matrices/ranks/qrels/alpha/quality; all1,485 real automatic
top10s match the original function observed at its first metric boundary, before oracle
execution. Independent CPU replay checks complete top100 and metric outputs. Real index
build telemetry is separate from encoding/query stages; temporal increment means and
modeled total means are not live pipeline p95.

Local native BM25/E5 means decline with intervals including zero; hybrid .198335→.173203
has negative group interval. Keep these findings and the fast reference. Derived query
times are heuristic and document event times absent; source unknown-affinity .5 does not
establish validity or hard filtering. Audit query-event roles/fallback on train before
further routing. 206 tests with explicit source integration (202+4 skips by default),
local tracking and [report](../m4_timelyrag_reference_report.md) verified. Final test closed.

### ADR-021: Text-only date roles with explicit abstention before QET ablation
Date: 2026-11-28
Status: ACCEPTED for audited input representation and frozen experiment; no ranking adoption

Separate query-date mention/role analysis from source auto ranking and gold-bearing records.
Preserve text resolution extents, normalized offsets, missing years and conflicts. A full
calendar day canonicalizes to naive midnight; year/month bounds are uncertainty, never
validity intervals or forced precise QET. Prefer unique explicit as-of, otherwise policy;
coarse/ambiguous/conflicting/comparative targets preserve fast ranking. None must not be
passed into a native insertion fallback to implement abstention. Policy start/after dates
are heuristic anchors; no event-time/applicability gold is inferred.

Train-only audit covers2058 queries,40 inspected groups, cached500 top100 pools. Selection
267/2058 is coverage, not accuracy; source employment-cue matches1478 are not an error rate.
Unknown insertion/event metadata remains unknown; candidates/qrels are not filtered.
No new GPU inference or held-out role analysis. Freeze QET-only train500 comparison before
any retrieval evaluation: preserve native coefficients/gates, ties, original granularity
helpers, query text, document fallback and pools; retain fast/native controls. Keep this
module removable if paired quality evidence fails. No default-ranking change.

Evidence: exact seven-file/manifest replay,242 CPU cases with upstream integration,
metadata-only local tracking, [audit report](../m4_query_time_audit_report.md). No measured
retrieval improvement, new router fit or validation/test experiment in this increment.

### ADR-022: QET-only shared kernel and failed train promotion gate
Date: 2026-11-28
Status: ACCEPTED experimental boundary; REJECTED for default ranking adoption

Share the existing native auto kernel behind a new explicit naive-QET entry point;
keep its old public API/diagnostics and all non-QET helpers unchanged. A separate text-only
policy preserves exact fast ranks/scores on abstention. Pin the preceding parser and
contract before scoring. Use cached train500 pools, not reconstructed full-corpus scores;
record restricted corpus-axis NumPy ties and unchanged-fast tie control explicitly.

Before outcomes fix primary role-QET vs fast, positive mean/positive group-lower-bound
promotion gate, and secondary native-fast/same-bypass-native controls. Native original
code runs privately to its first metric boundary, with no benchmark gold or oracle.
All500/63 native/override top10s match;20 non-timing files replay exactly.

Role-QET nDCG0.194445 vs fast0.197016; primary−0.002570 interval crosses zero. Gate fails:
no new validation/test, tuning or adoption. Improvement over all-query native is mostly
bypass; date-only advantage is unestablished. Keep source/fast baselines and the removable
experimental entry point. Next audit document rule dates on train rather than promote
another query-only heuristic.262 tests with source integration and metadata-only logging
verified. Evidence: [report](../m4_qet_ablation_report.md).

### ADR-023: Passage rule-start day is an independent text signal

Status: ACCEPTED for the training audit.

Represent a unique explicit rule-start day separately from document insertion.
Keep date mentions and preserve unknowns for unresolved starts. A passage day carries
no end date or historical availability assertion. The pinned extractor produced
5,515 selected days in 18,682 distinct training passages, of which 1,029 differed from
insertion. Future work can test exact policy-start matches as a ranking feature.
See [audit evidence](../m4_document_time_audit_report.md).

## Decision entry template

```text
### ADR-XXX: <short title>
Date: YYYY-MM-DD
Status: PROPOSED | ACCEPTED | SUPERSEDED
Context:
Options considered:
Decision:
Evidence / benchmark / issue:
Consequences and reversal plan:
```

Do not mark provisional decisions accepted solely because a code agent likes a particular technology.

### ADR-024: Separate inner router targets from procedural outer evaluation
Date: 2026-12-01
Status: ACCEPTED as an experiment data boundary; no method-superiority claim

A router evaluation split must be excluded from every neural fit that produces its
training targets, not only from the router estimator. The N1 runner reserves408
Company train queries by existing group, generates1650 targets using four inner
base-model fits, freezes gain/cost/logistic models, then runs the final outer model.
Fit qrel maps contain fit IDs only; inference feature columns are whitelisted.
Fixed final neural epochs avoid selecting on a score fold. Code and CPU tests enforce
partition coverage, label access and predictions-before-metrics. Historical train
exposure is explicit; this is procedural isolation, not a fresh final test. See
`../router_nested_protocol.md`. No change to historical R2b/R3 runners or product APIs.

### ADR-025: Local demo service (FastAPI + React) over the frozen research pipeline
Date: 2026-12-01
Status: ACCEPTED for a local demonstration; no throughput, latency SLO or production claim

Context: the user asked for a web service; the research milestones it depends on (R2b, R3,
VAR-CE, transfer) are measured. Decision:
- `temporalproof.service` with FastAPI (already locked via mlflow; pinned in a `service`
  extra) and the research ranking functions reused unchanged; a test asserts equality with
  `var_components.component_rankings`;
- no database in this stage (read-only benchmark corpus); a single uvicorn worker with an
  inference lock;
- React 19 + TypeScript + Vite + Tailwind v4 + Radix primitives, served by unprivileged nginx;
- Docker Compose with data, models and checkpoints mounted read-only, since TimelyRAG
  redistribution terms are unresolved; nothing from data/, models/ or artifacts/ is baked in;
- Company test-partition queries are never indexed.
Consequences / reversal: the second stage (user documents, revisions, as-of search,
`review_required`) adds persistence with migrations behind the same engine interface. The
service can be removed without touching research code. See `../service.md`.

### ADR-026: Knowledge-base persistence (SQLite + Alembic) and the ChangeImpact rule
Date: 2026-12-01
Status: ACCEPTED for the local demo

Decision: user documents live in SQLite via SQLAlchemy 2 with Alembic migrations applied on
start (versions pinned in the `service` extra, already present in the lock). Postgres
(ADR "PostgreSQL when persistence is necessary") is deferred: it needs a server image and
gives no benefit for a single-user local demo; the code uses no SQLite-specific SQL beyond
connection pragmas. Revisions are append-only; validity is `[valid_from, valid_until)` with
implicit ends from the next dated revision; unknown starts stay `unknown`. ChangeImpact
stores a SHA-256 snapshot per citation and raises `review_required` only when a new
revision can apply to the answer's date (present-day answers always; historical answers
only if dated on/after the revision start) and a cited text is no longer present verbatim.
It never marks an answer false (AGENTS.md). Evidence: `tests/test_kb.py`, migration
`compare_metadata` test. Reversal: switch `TP_DB_URL` to Postgres and run the same tests.

### ADR-027: Portable budget policies in nested research runs
Date:2026-12-09
Status:ACCEPTED for NC7 research, not a deployment choice

The nested experiment accepts an optional frozen JSON budget-policy artifact bound to
its group plan. Pre-deep decisions are serialized before CE execution; expensive full
outputs may then be cached for offline comparisons. Ridge and a fixed RandomForest
share the feature whitelist and budget rule. Forest public tree arrays are exported
and checked against sklearn prediction; no pickle/model-code deserialization.

Outer-fold index defaults to0 and reproduces the original N1 plan exactly. New indices
are used only with separately committed plans/configs. This extends research runners;
service/API/database and historical scoring formulas stay unchanged. See
`../nc7_nested_replication_protocol.md` and CPU contracts in test_nc7_nested_replication.

### ADR-028: Opt-in frozen policy deployment and actual selective HTTP inference
Date:2026-12-18
Status:ACCEPTED software integration; empirical advantage unestablished

TP_PIPELINE_MANIFEST binds JSON-only Company-trained Ridge parameters to exact encoder/
reranker hashes, corpus/split and inference recipe. Without this explicit setting the
legacy service methods remain available as before. Invalid manifests or mismatched
weights fail startup; no policy silently attaches to a different R2b/R3 checkpoint.
Pre-deep features use query text and sparse/dense/RRF outputs only; free-text query
insertion is unknown. Adaptive chooses fast or global fusion, margin/random are fixed
controls. Decisions freeze before CE execution; multiple methods share one CE union.
The API exposes per-method decisions and required CE pairs, separate from request total.
The web offers these methods only when the deployment is available. Tests validate real
CE skipping, research ranking parity, label independence and checksum rejection.

NC12 explicitly uses longest_first pair truncation through a small tokenizer adapter;
historical PortableCrossEncoder behavior is unchanged. This allows long questions but
can truncate temporal information. No database schema/migration or new model training.
Reversal: unset TP_PIPELINE_MANIFEST to return to the historical default deployment.
