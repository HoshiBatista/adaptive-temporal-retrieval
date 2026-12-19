# TemporalProof — verified project status and agent handoff

### H10 training prepared for GPU launch

User authorizes H10–H13 checks. First-stage H10 uses two new optimizer seeds
1730/1731 on the unchanged NC27 random-negative schedule and241updates.
Cyclic R_next controls and same-seed S/O are fixed before new outcomes.
Protocol docs/h10_protocol_ru.md, config configs/experiments/h10_v1.json.
Historical 409Company development/399groups, reserve untouched. Runtime and
train-tuned single-encoder weights are separate pending checks. Controller
experiments/supervise_h10.py runs sequentially, commits each terminal and then
runs analysis/replay. Actual state artifacts/h10_control_v1/status.json.
Do not overwrite roots or launch duplicate controllers. H11 follows H10,
H12 remains conditional on teacher results and H13 on valid version labels.

### NC27b exploratory fusion analysis

Replayed NC27 ranks on the same 409 Company development queries, 399 groups.
Adding BM25 reduced the three-seed source advantage over matched other by
0.03051 nDCG@10. At seed 1729 nested fusion reached 0.33914 versus 0.33268
for flat fusion. Their 99% interval includes zero, so H9 did not meet its
criterion. A subsequent weighted control reached 0.33881. No new training,
deployment, timing or reserved evaluation. All three CPU replays passed.
See [NC27b](../nc27b_fusion_report_ru.md) for limitations and proposed controls.

### NC27 complete after aggregation recovery; all ten jobs verified

- Ten241update GPU jobs finished, sum elapsed4197.98s. All per-job evidence committed.
  Source−matched-other averaged across3fixed seeds dense+.037415,97.5%groupCI
  [+.025030,+.050735], all3seed deltas positive. Hybrid+.006904CI[-.002886,+.016725],
  superiority unestablished. Company409queries/399groups, historical development.
- Single-seed random control dense.324201 exceeds source dense means. Primary
  controlled-origin result is not global source-negative superiority. No seed/model
  winner promoted, no fresh final test/native-validity/novelty claim.
- Controller failed only during analysis: absent score_group_of, existing group_of
  covers all1650fit/scoreIDs. Separate complete_nc27_analysis.py restores canonical
  groups and verifies disjointness. Original pinned analyzer/config/training sources
  and weights unchanged. Recovery analysis snapshot3d5765a, exact scientific replay
  plus independent historical recovery-source hash verification passes.
- All ten published terminals/source/checkpoints/support/mining/batches/embedding→
  ranks/originalgold/pairedCI checked. Failed controller status preserved as history.
  Actual completion artifacts/nc27_control_v1/completion.json and committed
  experiments/results/nc27_completion_v1.json. Do not restart training or controller.
- Full752passed/6optional skips/1oldSQLAlchemywarning15.70s after recovery;
  Ruff lint/format617files passes with existing
  frozen NC19 format exclusion. GPU idle. NC28–NC32 remain pending, reserve intact.
  Report docs/nc27_training_report_ru.md includes all controls and precise limits.

### 2026-12-19 — NC24–NC26 development controls complete; NC27 extended jobs staged

- User authorizes sequential NC24–NC32 plan. NC24 fit409/score408groups399, exact204
  deep calls, full−random−.002176 and full−density+.001791, both97.5%CI include0.
  99shuffled-training controls descriptive, no formal permutation p-value. Full
  training/decisions/source/gold replay passes. No practically useful router claim.
- Historical NC9 seed replay initially stopped on core source drift. An isolated
  historical source copy restores recorded core e628ab0 with current verifier and
  supplied local inputs.12checkpoints/4908traces/12quality+7router contrasts pass.
  Three target signs agree88.02%, conditional on historical fixed E5/pool/recipe.
- NC25 same409fit/408score, exact10200pairs/batch. Adaptive−binary+.004669,
  adaptive−fixed25−.003092; both97.5%CI include0. Full CPU replay passes.
  Fresh GPU2448CE-stage operations,816/policy,20400pairs each,all2448rank parity.
  Total stage seconds adaptive42.77/binary49.14/fixed2537.66. Excludes retrieval,
  routing/knapsack and HTTP. Runtime source/trace/budget replay passes.
- NC26 five25candidate selection methods,samepool/slots/fusion. Learned−top25
  −.008699,97.5%CI[-.015936,-.001775]; learned−random+.002170,CIincludes0.
  No policy adoption. Full pre-CE feature/training/selection/rank/gold replay passes.
  Fixed25near-duplicate comparator is distinct from original variable-cost VAR-CE.
- NC27 ten241update jobs prepared,common1028queries/997groups/2568examples.
  Sixmatched source/other across3optimizer seeds plus4descriptive mining controls.
  7712presentations,three support passes plus8examples; not old fullFC replication.
  Staged teacher hashes/support/unique-negative counts verified before fit. Initial
  absolute-path runner checksum refreshed before staging/fitting, no outcome-based
  correction. Protocol docs/nc27_training_protocol_ru.md, source runners pinned.
  Controller experiments/supervise_nc27_training.py runs one GPU job at a time,
  records per-job commits, stops on failure and replays all ten before final result.
  Check artifacts/nc27_control_v1/status.json for actual running state; do not launch
  a second controller or overwrite roots. Analysis must wait for all ten jobs.
- Full751passed/6optional skips/1oldSQLAlchemywarning16.08s. New4meaningful tests,
  Ruff checks required before queue launch. Old core/API/dependencies/weights and
  reserve2216/1370 unchanged. Practical NI/native-validity gates remain open.
  NC28–NC32 not executed yet. Reports docs/nc24_predictability_report_ru.md,
  docs/nc25_depth_report_ru.md and docs/nc26_candidate_report_ru.md.

### 2026-12-19 — NC19–NC23 complete/replayed; thesis exports and final checks pass

- All five authorized directions completed within available evidence: NC19 factorial
  router contract; NC20 five optimizer/mining seed trajectories; NC21v2 two matched
  negative trajectories; NC22 one anchored trajectory and known KOdev; NC23 source
  audit and available native TimelyRAG auto-path. Eight new GPU fit jobs, each128
  updates from base, no full3epoch replication/HPO/seed promotion. All terminal.
- NC19three98.3333%CI include0; no isolated input-contract quality cause. NC20four
  98.75%CI include0; descriptive optimization/mining SD does not establish population
  variance/full-training stability. Matched NC21v2 uses1028queries/997groups after
  symmetric whole-query removal of38alias-imbalanced queries BEFORE fitting; no v1
  model fit. Dense other−source−.037227,97.5%CI[-.053116,-.022508]; hybrid inconclusive.
- NC22fixedlambda1: Company anchor−reference−.003770,97.5%CI includes0; known KOdev
  +.004536[+.000947,+.008289]. Positive KOdevelopment contrast, no Company NI,
  zero-shot superiority, TEMPO generalization or full negative-transfer elimination.
- NC23known-auto−native-base−.041659,95%CI[-.057922,-.025988]; all818original auto
  top10parity cases pass, real-query oracle forbidden. Native tie protocol differs
  from ID-ascending RRF; not whole-paper or document-validity reproduction.
  Q-TIE404/TempRetrieverempty/Nobel401 are checked-URL blockers. TDBench has projected
  row labels but mapping/rights/splits/evaluator gate unresolved; no patient texts
  published or SQL/LLM evaluator executed. Raw schema/count inspection disclosed.
- All five full local source/input/rank-or-decision/gold/group-CI replays pass;
  source audit replay passes. No src/API/UI/dependency/weight replacement. Core
  snapshot bb4b1063f75ad5d63a647763fa9dc225c606b81ed474f156b1dc39c494bbd4ef intact.
  `.ruff.toml` extends existing config and excludes only checksum-pinned NC19 runner
  from formatter (adjacent warning-string join); lint still checks it. No executed
  scientific source or pinned plan altered to satisfy formatting.
- Final747passed/6optional skips/1oldSQLAlchemywarning14.43s; Ruff lint passes,
  formatter592files passes plus1explicit frozen exclusion.79oldnumeric guards;
  thesis70sections/52captioned tables/12figures/0xref problems. New results rely on
  their own committed experiment manifests and complete replays, not new79guard scope.
- Thesis6.24–6.28/tables6.37–6.41/figure6.12, bibliography64, contribution/FAQ/matrix/
  deck/speech updated. New artifacts/thesis_nc23_v1DOCX/HTML/PPTX/offlineHTML source/
  structure replay passes:2229DOCXparagraphs/53tables/12media,17slides,1008speechwords
  estimated7.75–9.16min. Manifestexperiments/results/nc23_thesis_build_v1.json.
  No Office visual review/PDF/finalpagination/universitytemplate/live rehearsal.
- Reserved2216queries/1370groups remain without new neural outcomes; practical NI
  margin and native-validity gate still open. No new deployed policy, novelty/SOTA
  claim, active GPU worker or automatic queue. Next action: agree defensible thesis
  contribution/practical target with supervisor; do not launch historical pending jobs.
  Master report docs/nc19_23_completed_report_ru.md preserves precise bounds/commands.

### 2026-12-19 — NC20 five trajectories complete/replayed; corrected NC21 starts next

- NC20source5180e85 five128update CUDA runs terminal,~273s/job,whole queue1369.21s.
  Fixed1241fit/409score399groups/support/batches,one GPU,other small CPU/source-audit work
  disclosed. Hybrid means ref.309585,opt1730.310389,opt1731.310452,mining1730.309997,
  mining1731.311732; four primary98.75%group intervals include0. No winner promotion.
  Descriptive optimization SD.000484,mining.001140,not population variance/full-training
  stability. Full source/support/checkpoint/embedding/rank/gold/interval replay passes.
- Additional pre-NC21alias audit found92paired examples across38queries with unequal
  unique negative-text counts despite7slots. No NC21model had been fitted. Whole queries
  excluded symmetrically before score; original caches/plans preserved. Corrected
  source3175779/protocolv2:1028queries/997groups/common support,teacher arrays reused
  with verified hardlink lineage,newrootartifacts/nc21_controlled_v2. Focused test
  confirms whole-query filtering before fitting. Do not run original v1matched jobs.
- Later fixed anchor/external and native-reference source controls committedd48e267
  before new quality analysis;2oracle-boundary tests and3synthetic native parity cases
  pass. Source availability blockers are not reported as full paper reproduction.
- Next2NC21v2CUDAjobs then replay/report; then NC22anchor and known KOdev; NC23audit
  and available nativeTimelyRAG control last. Reserved2216queries untouched, no NI or
  native-validity claim. docs/nc20_encoder_report_ru.md. Current full suite744pass/
  6optional skips before3newfocused tests; final full-suite rerun pending.

### 2026-12-19 — NC20–22 protocol/cache/resource preflight complete; model studies next

- Protocol/configcd90351 frozen before fitting:128updates,32examples,7negatives,
  fixed1241fit/409score groups, no epoch selection; opt/mining perturbations, matched
  source/non-record pilot and lambda1base anchoring prespecified. No reserved outcomes.
- Original pinned E5 CUDA caches prepared:30000corpus512/256,fit query128 and baseline
  score vectors. Matching1066queries/1034groups passes minimum200group gate; each pair
  fixed base cosine difference≤.02,character-length ratio[.5,2]. No matching by gold
  outcomes or temporal-validity claim. Metadata1066is actual audited support.
- Separate3update GPU resource smoke passes,11.41swall,peak allocated3594899456/
  reserved4523556864bytes, FP32/TF32off. No quality scoring or budget choice from smoke.
  Base loading logs unexpected position_ids buffer and checkpointing disables use_cache;
  logs preserved, not official source/output parity. Three focused pure tests pass.
- Next execute NC20fivefixed trajectories then source/embedding/gold replay; NC21two
  common-support trajectories, NC22anchored trajectory/knownKOdev only after preceding
  stage. All are short-budget development pilots; last fixed state, no HPO/resume.

### 2026-12-19 — NC19 step1 complete; steps2–5 authorized next

- User authorizes all five proposed research directions sequentially; see
  docs/nc19_research_sequence_ru.md. Reserved2216queries untouched, no NI/new SOTA claim.
- Factorial router experiment completed on409fit/408score(399groups), historical
  Company-train development. Four train input cells, fixed matched-service target,
  model/OOF rule, score alwaysunknown/top300. Freeze hash committedb555e39 before
  new score-gold analysis; absolute runner checksum corrected8c63e96 before any fit.
- Primary family3,98.3333%CI: unknown-known−.003136[-.008859,+.002030]; depth300-100
  +.002079[-.001849,+.006310]; interaction+.004526[-.003453,+.013897]. All include0.
  Calls known100259/unknown100142/known300226/unknown300227; unequal actual budgets
  disclosed. No single-factor quality explanation or service adoption established.
- Full input/portable-decision/gold/factorial replay passes; one focused factorial test
  passes. No new GPU collection required. Step2 prepare fixed-budget encoder studies
  next; no such new result claimed yet. docs/nc19_contract_report_ru.md.

### 2026-12-19 — NC18 router study complete/replayed; no new policy adopted

- Request: resolve router questions. Preregistered5283a30 pushed before collection,
  40900CUDA CE pairs111.86s, exact service recipe. Group-separated1241model fit /
  409router fit /408score(399groups), historical official-train exposure disclosed.
- Three fixed Ridge candidates and5group-OOF threshold calibration frozen818e8a0;
  decisions hash committed01cdfbd before new score-gold evaluation. No HPO, reserved
  cohort untouched, no new neural training or external/test inference.
- Primary family3,98.3333%group intervals4000/1729: gain50-random−.002076
  [-.009890,+.005620]; gain50-density+.000283[-.011062,+.011705]; deployed-random
  −.002628[-.010579,+.004835]. All include0; superiority/equivalence not established.
  Nominal50% yields227/408calls,55.64%; training thresholds are not hard online caps.
- Score means fast.301436/global.319931/deployed.310866/gain50.309650. Global gain
  counts118positive/77negative/213tie; outcome oracle.345871 is offline/nondeployable.
  Deployed misses47positives and selects54negatives; descriptive benefitAUC.4562,
  corrected gain.4892. These do not prove all features/routers universally useless.
- Post-hoc label-free contract audit: original known insertion/top100 features versus
  HTTP unknown insertion/top300, same409IDs old policy calls99→271,184flips. Linear
  score difference+.033996 decomposes mechanically, not causal quality attribution.
  Matched candidates use service features but also differ in targets/calibration;
  effect of one correction not isolated. Historical deployment/config remain intact.
- Full verifier retrains on409only, replays OOF thresholds/portable params/pre-gold
  decisions/density exact-count/source/group/gold/metrics. Prior900NC14+1200NC13HTTP
  traces replay: actual5800adaptive/shuffle pairs vs10000global; old mean100request
  wall25.2073vs33.9533s(25.76%lower). No new-candidate latency/NI/ms-matched superiority
  or request peak VRAM claim. Old validation-gold replay isolated from new model fitting.
- Thesis6.23/table6.36/figure6.11, FAQ/contribution/deck/speech updated;65sections/
  47captioned tables/11figures/0xref problems and79old numerical guards pass. New
  artifacts/thesis_nc18_v2DOCX/HTML/17slidePPTX/HTML structural/source replay passes;
  v1 preserved before caption correction. DOCX2123paragraphs/48tables/11media,982speech
  words7.55–8.93min estimate; no human rehearsal/PDF/Office visual/university template.
- Full740passed/6optional skips/1existing SQLAlchemy warning; Ruff check/format568files
  pass. Core/API/UI/dependencies unchanged, web/build not rerun. No GPU workers/queues.
- Decision: completed negative/inconclusive study of this router family, no automatic
  sweep or secondary winner adoption. Positive adaptive hypothesis unconfirmed.
  Future NI requires independently justified practical margin/N/target population;
  reserve2216queries/1370groups must not be consumed to select tolerance post hoc.
  See docs/nc18_router_report_ru.md and experiments/results/nc18_router*_v1.json.

### 2026-12-19 — NC18 matched training collection/replay complete; candidates not scored yet

- Source5283a30 pushed before collection;40900actualCUDA CE pairs in111.86s, exact
  service recipe and query.strip. Full CPU fast/features/pre-CE route/logit/gold replay
  passed. Neural weights/core/service remain unchanged; no reserved/validation/test gold.
- Additional explicitly post-hoc label-free contract audit verifies original feature
  hashes/policy lineage: same409IDs, original feature calls99vs service-feature271,
  184route flips. Known-date/top100 versus unknown-date/top300 changes are confirmed;
  score delta+.033996 decomposes linearly. This is not causal quality attribution.
- Read-only replay of measured900NC14 and1200NC13HTTP traces passes. Historical
  counterbalanced adaptive100request mean25.2073s vs global33.9533s,42%fewer CE pairs;
  these are old development measurements, not new-policy timing/NI/request peak VRAM.
- Next freeze all candidate decisions from409training labels before reading408score
  gold, then evaluate the predeclared family3. See docs/nc18_router_protocol.md.

### 2026-12-19 — NC18 router closure study frozen; new results pending

- User requests resolving router questions. Matched-recipe development study prepared:
  409official-train router-fit queries vs408group-disjoint score queries, both excluded
  from1241encoder/CE model-fit groups. Source/config/protocol commit precedes collection.
- Three fixed Ridge candidates, group-OOF threshold calibration, primary family3 at
  nominal50% budget vs same-call random/density and deployed-vs-random; no HPO.
  Stored pre-gold decisions, outcome-oracle/error/feature diagnostics. Historical exposure
  disclosed; reserved2216/1370 untouched, NI marginnull and no confirmatory inference.
- Four focused tests pass: group folds, exact-budget oracle, missing/whitelist portable
  models, and freeze refusing score-label access. Existing core/service unchanged.
- Next collect40900CE pairs onGPU with the same HTTP recipe, freeze candidates, evaluate
  and replay old measured HTTP evidence. Do not adopt a secondary winner or invent NI.
  See docs/nc18_router_protocol.md; no new result claimed in this entry.

### 2026-12-19 — NC17 five directions handled; GPU idle, scientific gates explicit

- No university requirements or practical quality-loss margin supplied; do not invent
  formatting or select NI tolerance after seeing outcomes. Editorial step1 completed;
  historical entries below describe their original stage, not pending active jobs.
- Frozen source c77f09e paired Ko-StrategyQA:592dev queries/375original-question
  groups,9251docs perlanguage, four dense/hybrid arms plus BM25. CUDA123s, no fitting.
  KO tuned-zero hybrid−.008322, EN−.003577, interaction−.004745; all adjusted98.333%group
  intervals include0. No positive transfer/causal language effect established. Raw data
  audited with licensing conflicts disclosed, no redistribution; exact overlap0 does
  not establish semantic or pretraining cleanliness.
- Reserved2216queries/1370groups at a4ad2ef before dev quality inspection, with source
  train split not used by Company model/router. Metadata/sample text already audited;
  no new neural outcomes on reserve. Do not spend it before confirmatory gates close.
- Matched-deployment precision pilot408train queries/399groups, disjoint1241model-fit
  and409router-fit IDs. Raw v1 preserved. Missing HTTP strip at one query prompted a
  separately preregistered full corrected v2:40800CE pairs/114.43s, source aeee32c,
  adaptive-global−.009065, exploratory95%CI[-.016986,-.001201]. Both runs have identical
  quality means but are not independent samples. No latency saving inferred from shared
  CE calls. Practical margin, justified N and Company-to-reserve variance transfer open;
  readiness v2 remains false, no confirmatory NI performed.
- Date provenance checked254versions:254snapshot dates equal publication, text clauses
  not gold validity. SixverifiedTLS errors/upstream404 remain; questions prepared, not
  sent. Recovered vanished NC14archive in persistent storage with original SHA, old
  NC15audit passes again. Other historical dangling inputs explicitly not restored.
- Independent clean clone6d72fec +new Python3.14.6 minimal venv, Torch/Transformers/
  sklearn/MLflow absent: CPU source/gold/rank replay passes592transfer/408HTTPpilot/
  409NC16queries in8.45s. Supplied same-host inputs, not new physical machine/download
  or neural run; symlinks are not filesystem read-only. Docker unavailable in WSL.
- Updated thesis62references/64sections/46captioned tables/10figures,0xref problems;
  old79numeric guards pass. New ignored exports artifacts/thesis_nc17_v1: DOCX2101
  paragraphs/47tables/10media and17slidePPTX; source/output hashes and structural replay
  pass. Speech estimate7.41–8.75min is not measured rehearsal. University template,
  final pagination/PDF/Office visual review/live rehearsal still open.
- Full suite736passed/6optional skips/1existing SQLAlchemy warning; Ruff check/format
  pass559Pythonfiles. Core src/dependencies
  and API/UI unchanged, web/build not rerun. No supervisors or deferred GPU work.
  Reports: docs/nc17_completed_report_ru.md and docs/nc17_reproduction_report_ru.md.
  Small manifests/configs/aggregates tracked; raw/models/vectors/logits/Office ignored.

### 2026-12-19 — NC17 step1 editorial audit complete; independent-language audit next

- User authorizes all five proposed improvements sequentially; no university/quality-loss
  requirements supplied (user explicitly says none yet). No invented template/NI margin.
- FAQ/introduction/conclusion/contribution/README updated for completed NC13–NC16:
  independent negative transfer, local fixation vs remote publication, unjudged negatives,
  temporal causality and grouping/pretraining limits. Historical research status marked.
  Existing numeric evidence unchanged. Targeted11tests pass including79claims/xrefs.
- Next audit: compact paired Korean/English retrieval candidate; no new outcomes or
  GPU work yet. Old Office exports preserved; rebuild only after the new text is final.
  See docs/nc17_editorial_audit_ru.md.

### 2026-12-19 — NC16 planned steps3–5 handled; GPU idle

- Step3 completed a preregistered source3559b83 candidate-allocation CUDA pilot on
  409N1-inner0train score queries/399groups, separated from1241model-fit queries.
  Equal100pools, protectedRRFtop10, sparse/dense round-robin, same frozen E5/CE,
  explicit longest_first;81800actual CE pairs,187.16sjob, no new model training.
  Cache64probe maxabs2.98e-8;409/409RRFhead100match historical N1. Native applicability
  not evaluated; validation/test/external gold not opened. All pools/ranks before gold.
- Primary family2,97.5%group intervals: Recall100 delta−.014059[-.029590,+.000003];
  fused nDCG10+.001143[-.000942,+.003607]. Neither establishes improvement; balanced
  rescues4/loses-all6queries,11added/28removedpublished positives. No service adoption.
  Source-tree replay checks138files at recorded commit plus original train gold/logits;
  new runtime scopes/peakVRAM are not live HTTP or cold-index throughput.
- Step4 readiness/protocol prepared; confirmatory inference blocked by unselected
  practical margin, fresh audited cohort, and matched-deployment precision/sample-size
  justification. Existing NC14 pilot is a different policy/CE; no outcome-based margin.
- Step5 exported draftDOCX/HTML and17slidePPTX/offlineHTML to artifacts/thesis_nc16_v2;
  explicit13input order, builder/source/output hashes and Office structural replay pass.
  Demo/speech/slides aligned with actual API/UI and evidence limits. University template,
  final pagination/PDF/visual-office-review/live rehearsal remain unverified, not promised.
- Full suite733passed/6optional skips/1existing SQLAlchemy warning; Ruff check/format
  pass535Pythonfiles. Thesis xrefs62sections/44captioned tables/9figures,0problems;
  79registered historical numerical guards pass. Research env/endpoints/web unchanged;
  web/build not repeated. Docs toolchain isolated. No active GPU workers/deferred queues.
  Reports: docs/nc16_candidates_report_ru.md, docs/nc16_confirmation_plan_ru.md,
  docs/nc16_thesis_export_report_ru.md. Raw/models/full traces/Office exports ignored.

### 2026-12-18 — NC15 steps1/2 bounded diagnostic complete; no GPU jobs

- Completed within the user's one-hour cap; only steps1/2, no further queue launched.
- Step1: full corpus/version graph and1002train QA,144same-language/family previous
  links,855gold refs,201supersedes verified. Native applicability semantics/evaluator
  remain blocked; report details TLS errors and upstream404, no held-out QA/gold read.
- Step2: frozen ab1972e pilot uses1675fit/383calibration training query texts only;
  threshold0.9047619,495Company validation and1101already-exposed external decisions
  persisted before accessing cached metrics. External rank/original-gold replay passes;
  Company historical hash/mean replay only. Different Company/external model recipes
  explicitly disclosed; no combined primary contrast or fresh confirmatory claim.
- External guard/script both choose zero-shot everywhere, reproducing0.238123nDCG.
  Company trigram fallback0.334898 vs tuned0.345107; delta−0.010209,
  exploratory95%CI[-0.018057,-0.004143]. Matched-random advantage unestablished;
  script baseline mean0.344967. Guard not deployed; new inference/latency unmeasured.
- Both new CPU replays pass. Full suite725passed/6optional skips/1existing SQLAlchemy
  warning; Ruff check and format pass521files. UI/service endpoints/dependencies
  unchanged; web/build not repeated. Model/vocabulary/decisions/raw remain ignored.
  Reports: docs/nc15_temporal_audit_report_ru.md and docs/nc15_fallback_report_ru.md.

### 2026-12-18 — NC15 bounded step1 complete; step2 train-only pilot next

- User authorizes steps1/2 only if within one hour; budget18:22–19:22UTC.
- Expanded hash-pinned Adaptive Knowledge audit to1002train QA/common corpus:
  144/144native previous-version links resolve within language/family, changed hashes,
  earlier publication, acyclic;855/855gold evidence spans/hashes/document links match.
  All855gold fact starts equal source publication;201supersession boundaries resolve.
  Strict native document-validity semantics remains unresolved; no held-out QA/gold
  decoding or neural temporal benchmark.6source URLs blocked by verified-TLS errors;
  upstream code API404. No TLS bypass. Safe chunk projection excludes fact/annotation
  metadata. CPU audit replay passes; graph/projection contract tests cover wrong-language
  links, cycles, ambiguous keys and annotation exclusion. See NC15 report/protocol.

### 2026-12-18 — NC14 completed, source-preserving integration; GPU idle

- All six authorized thesis/research follow-ups handled. Isolated branch merged only
  after NC13 terminal success, preserving all recorded source commits; no force/rebase.
- NC13r finished1101queries/1097groups/3domains, CPU verified. P1−.014989,
  98.333%CI[-.022520,-.006604] is negative transfer; P2/P3 inconclusive. NC14 decomposes
  243head100 misses/166pool misses and299fusion gains/303regressions/499ties; all domains
  and symmetric examples retained. No retuning on observed external outcomes.
- Preregistered32query diagnostic complete/replayed;24long head-tail gain interval
  includes0. Frozen main external policy unchanged.
- NC14 HTTP supervisor24648/server24655 exited normally.900requests+27warmups,
 3counterbalanced c1blocks; same100validation queries/99groups. Adaptive/shuffled
  5800actual CE pairs per block vs global10000. Mean100request wall25.207/25.242/33.953s.
  Quality adaptive-global−.005933,95%CI[-.020738,+.009168]; no NI/superiority claim.
  Source67718fb/corebb4b1063, dirty=false at launch; relevant helpers/inputs verified.
  Full traces artifacts/nc14_matched_http_v1; log research_nc14_http_20261218/workload.log.
- Added measured900trace/source/gold/CUDA-FP32-TF32off verifier, block-spread figure and
  report. Readiness memory is not request peak VRAM. Loopback/reused validation scope.
- Thesis RU/EN abstract, introduction/review/method/results/conclusion/speech/QA aligned;
 60references,79numeric guards, explicit contribution bounds and local-vs-remote provenance.
- New isolated minimal-service venv and independent clean clone without raw/models:
 77tests/0skips + standalone-wheel smoke. Explicit httpx2 dev dependency and minimal CI job.
  Full merged research suite719passed/6optional skips/1existing warning; Ruff passes.
  Historical source9ffc6f8 replay1101external/1200HTTP/32diagnostic also passes with GPU
  disabled; verification exports byte-identical. Existing env reused for that replay.
- Actual ChunQiuTR100train query/evidence records audited with explicit mixed-prefix
  exposure; hash-pinned Adaptive Knowledge v6 train50 audited with53evidence/fact refs
  and9supersedes links. Strict document-validity semantics/evaluator remain unresolved;
  NI margin/fresh confirmatory data unselected. No manufactured labels or hidden fit.
- New reports/figures/exports committed by milestone. See docs/nc14_completed_report_ru.md.
  GPU compute-process list empty; no active supervisors, retries or deferred publishers.
  Older running/waiting/source-freeze statements below are historical and superseded.

### NC13 completion — verified terminal handoff

- External terminal `finished`; completed-domain CPU replay published.
- Independent32query CUDA diagnostic and CPU replay completed; separate result commit.
- Full1200request API result was already measured/replayed; not rerun by this queue.
- See docs/nc13_completed_report.md for exact intervals and remaining data gates.
- No retries or new GPU work queued. Publication state is recorded separately in
  artifacts/nc13_safe_completion_v1/status.json; local commits do not imply a push.

### 2026-12-18 — NC14 thesis strengthening in isolated worktree; NC13 freeze preserved

- User explicitly requests all six thesis/research improvements in sequence. New work
  is on thesis/nc14-consolidation, /tmp/temporalproof-nc14-consolidation; published branch.
  Main core/frozen NC13 files unchanged. Do not merge until NC13 controller is terminal.
- Narrative/abstract/review/method/conclusion/speech aligned with measured NC9/NC13.
  Bounded contribution brief and three primary prior works added;60bibliography entries
  renumbered and checked. Four recorded source/protocol pairs CPU-verified; remote
  publication-before-run left unknown, test447 historical exposure disclosed.
- Actual ChunQiuTR train50queries/train50records audited; mixed prefix exposes
  272train/54val/43test IDs, all explicitly recorded. Re3 API404 is access blocker,
  not proof of nonexistence. Native document-valid-time empirical gate remains blocked.
- NC9 train-only precision pilot134queries/133groups; NI margin unselected, no fresh
  confirmatory NI. Counterbalanced900request HTTP control prepared with exact58deep
  adaptive/shuffled calls per100; waits for NC13 completion/GPU idle. Original100
  validation queries reused, not900independent quality observations.
- Fresh isolated minimal service venv:77passed/0skips plus standalone wheel smoke;
  fixed missing explicit TestClient dev dependency, added minimal-service CI job.
  Full new-worktree suite719passed/6optional skips/2existing warnings in original research
  env, Ruff passes.79numeric claims match committed aggregates; English API checked too.
- Pending: finish current politics/NC13 verification+long-query diagnostic, then merge
  the isolated branch preserving its source commits (no history rewrite), copy/link
  retained NC14 raw/log roots, run external error decomposition and bounded matched HTTP,
  verify metrics/counts, update thesis/handoff and publish separate milestone commits.
  The new minimal CI job has not yet been executed by GitHub Actions.

### 2026-12-18 — NC13 completion queue launched and verified alive

- External16536/compute16574 active in HSM; completion supervisor18312 verified alive,
  state waiting_external, source85d7784. Root artifacts/nc13_safe_completion_v1;
  stdout artifacts/research_nc13_completion_20261218_v2/completion.log. No second GPU job.
- After terminal external, CPU replay precedes the bounded32query CUDA diagnostic and
  its CPU replay; completed1200request API workload is not repeated. Resource failure
  remains explicitly failed; user cancellation blocks later work. No automatic retries.
- Runtime controller pins helper/config/protocol/source hashes. Keep src and frozen
  experiment files unchanged. Completion commits and pushes only exact allowed paths;
  clean tree, branch/destination/ancestry guards preserve unrelated work.
- Initial launcher18312's predecessor18299 exited before main because resolving the
  venv Python symlink selected system Python (missing package). Its separate launch log
  is retained; corrected launcher preserves the venv path. No experiment rerun occurred.
- To cancel: create artifacts/nc13_safe_completion_v1/cancel, stop supervisor18312 and
  external16536 plus its active child/process groups; inspect current child/PID files.
  Prior terminal entries and older prepared-only descriptions below are historical.

### 2026-12-18 — NC13 API/data/resource evidence verified; external recovery active

- Full1200request HTTP workload completed independently of failed NC12 external:
  validation100/99groups, six methods, concurrency1/2, frozen N1-inner0 deployment.
  CPU replay checks traces/quantiles/CE counts, published gold, validation-only input,
  recorded core/helpers/configs and paired bootstrap. API result/verification committed.
- Adaptive nDCG10 .374059, mean58CE pairs, c1p50/p95 259.70/431.81ms; global .379992,
  100pairs,344.92/492.84ms. Primary versus same-rate random expectation +.005080,
  95%CI[-.007242,+.017788]: advantage unestablished; no non-inferiority/equal-ms claim.
  Warm loopback, fixed method order; startup40.46s separate, request peak VRAM unmeasured.
- Actual50TempReason train-L2 and50ChronoQA unsplit-development records inspected.
  Pinned revisions, prefix hashes, schemas, rights/split/evaluator gaps recorded; raw
  stays ignored. CPU --verify replay passes100records. No new benchmark adopted;
  native document-valid-time data gate remains unresolved (fact time is distinct).
- Short64document pilot passed but missed sustained allocator slowdown. First NC13
  continuation interrupted for resource diagnosis; failed roots/logs preserved. Full
  4096document control: native timed out90s after34/64batches/reserved17.55GB;
  per-batch release finished23.23s, peak reserved2.485GB, all4096vectors bitwise equal.
  This supports scoped resource recovery, not a universal equivalence/driver-cause claim.
- Resource-only external supervisor16536/compute16574 active in
  artifacts/nc13_external_safe_v1, source7d1dd2e, current HSM. Reused history801 and
  validated caches; unchanged batch64/weights/precision/tokenization/pools/policy.
  Pooled results pending. Both earlier failed roots remain immutable. No GPU overlap.
- Long-query diagnostic preregistered/selected32IDs with unit-tested direct token IDs,
  fixed document budget and CPU replay. Completion queue prepared but not yet launched:
  verify terminal external, then independent bounded GPU diagnostic even after resource
  failure; user cancellation blocks continuation. Separate result/report commits and
  guarded push; no automatic retry or repeated1200request HTTP measurement.
- Thesis results/conclusion/defense/reproduction and evidence matrix now include the
  verified API/resource/data findings; no novelty or learned-router superiority claim.
  Validation: .venv/bin/pytest -q =>711passed,6optional skips,2existing warnings;
  .venv/bin/ruff check . and ruff format --check . pass (487files). No source/web changes;
  previous21web tests/build not repeated. Keep src and frozen experiment inputs unchanged.
- Older entries below are historical snapshots; their absent-API/pending claims are
  superseded by this verified handoff. See docs/nc13_gpu_and_api_report.md,
  docs/nc13_allocator_report_ru.md and docs/nc13_temporal_data_audit_ru.md.

### 2026-12-18 — NC12 terminal timeout; publish available verified work

- Latest user requests commit/push. External11171, HSM12139 and controller11222 are
  absent; GPU compute-process list empty. External failed/TimeoutExpired after the
  unchanged3600second HSM cap. Controller failed correctly and did not start HTTP work.
- History complete801queries, independently CPU-replayed and already published in
  nc12_external_history_v1.json. HSM saved23complete pretrained E5 passage chunks,
  94208/213818documents; all chunk SHA256/float32 headers/384dimensions and contiguous
  offsets checked before this publication. No completed HSM or politics quality scores.
- Public terminal inventory experiments/results/nc12_external_terminal_v1.json binds
  original status/logs, completed history export and retained HSM tensor hashes. Raw
  data/weights/tensors stay ignored. Original failed roots are preserved unchanged.
- No pooled external contrasts or full1200request HTTP results exist. The earlier18
  request CUDA smoke is separate runtime evidence, not the full quality/latency study.
- Source freeze ended. No jobs or deferred publisher remain active; this commit/push
  starts no continuation. Diagnose the slowdown before explicitly resuming cache-backed
  work; do not reuse the failed completion root or describe old waiting entries as live.

### 2026-12-18 10:45 UTC — history committed/verified; HSM progress stalled

- NC12 history complete801queries, elapsed3214.82s (53min35s), public domain export
  initially committed57721cc. Independent CPU replay now verifies artifact hashes,
  all per-query metrics/CE fusion and public domain means; verification attached to
  experiments/results/nc12_external_history_v1.json. No pooled contrast verdict yet.
- External11171 currently hsm, compute child12139; controller11222 waiting_external.
  HSM first E5 pass73728/213818documents; politics and1200request API workload remain.
  Last HSM block has not advanced for over12minutes despite process/GPU activity.
  GPU memory near16GB. Exact finish estimate unreliable while progress is stalled.
- The largest document in the current4096document block has782527characters; isolated
  CPU tokenization with the exact original E5 tokenizer/512cap finishes0.32s, so the
  observed stall is not established as a tokenizer bottleneck. No recipe change or
  GPU restart performed. Probe/partial replay logs under research_nc12_20261218.
- Existing1hour/domain cap and failure gate remain: a timeout preserves chunks and
  blocks later API work. Watch status instead of assuming continued completion.
  No core/frozen experiment source changed; original jobs remain active.

### 2026-12-18 — NC12 external/controller live; independent source replay complete

- External supervisor11171 and completion supervisor11222 verified alive, source5a70f7b.
  Status roots artifacts/nc12_external_v1 and artifacts/nc12_completion_v1; external
  history running, controller waiting_external. Logs/PIDs artifacts/research_nc12_20261218.
  Reused tensor chunks validate; no completed external domain/quality verdict yet.
- Keep src and frozen experiment/config inputs unchanged. Controller will verify ranks,
  then run1200adaptive/static/control HTTP requests sequentially on CUDA, generate report,
  commit meaningful results separately and push with destination/ancestry/file guards.
  Old NC10/NC11 stay failed. Stop BOTH current supervisors and any active child groups.
- Historical NC9 replay from clean detached9f9bbf7 worktree with local input links passes
  all12checkpoints/4908traces/12primary/7router contrasts. Existing locked environment
  reused, no new model inference or fresh-machine dependency-install claim. Public
  export experiments/results/nc12_reproduction_v1.json; local log historical_replay.log.
- Primary literature rechecked; bounded contribution and data-candidate gaps recorded in
  docs/nc12_contribution_review_ru.md. TempReason/ChronoQA are candidates, not adopted
  benchmarks; published native document-validity capability remains unresolved.

### 2026-12-18 — actual NC12 CUDA API smoke passed

- Committed source4fe5faf launched the real N1-bound service on RTX5060Ti, startup53.11s
  including first corpus-vector cache creation. Both model hashes match frozen pipeline.
- All18requests passed: three seeded examples × six independent methods, no query_id,
  no relevance metrics. Adaptive actual CE pairs100/100/0; margin0/100/0; random0/100/0;
  global100/100/100; VAR17/22/20; fast0/0/0. Both deep and skipped paths exercised.
  Export experiments/results/nc12_api_smoke_v1.json. Server11102 terminated normally;
  nvidia-smi confirms GPU free. No quality/savings superiority inferred from this smoke.
- Commit smoke evidence before new NC12 external/controller launch. Thereafter freeze
  src and listed experiment inputs; data/model/caches unchanged. Historical NC10/NC11
  remain failed. Full1200request measurement starts only after verified external success.

### 2026-12-18 — NC12 adaptive API and repaired external variant prepared

- Optional TP_PIPELINE_MANIFEST loads exact frozen N1-inner0 models and original409query
  Company-only Ridge parameters, dataset/split hashes and fixed inference recipe. Invalid
  feature schemas/weights/data fail startup. Adaptive/margin/random HTTP methods and UI
  integrated; actual decisions precede CE. Unit tests prove skipping, deep-ranking parity,
  shared CE, qrel independence and wrong-checkpoint rejection. ADR-028, docs/service.md.
- Original PortableCrossEncoder unchanged; NC12 opts into longest_first pair truncation.
  Offline real-tokenizer audit1101/1101success;412queries alone exceed384pair tokens
  (history315/hsm37/politics60), max3496query tokens. No relevance evaluation in preflight.
  New protocol docs/nc12_protocol.md, public frozen pipeline config and preflight export.
- New external root nc12_external_v1 will validate/reuse old sparse/E5 caches with
  unchanged embedding implementation and input/output identities. Old failed roots stay
  immutable. New controller nc12_completion_v1 verifies external ranks/aggregates, then
  measures1200real HTTP requests for six methods with fixed N1 deployment, one GPU service.
  Quality analysis uses100validation queries once, not concurrency replicates as new samples.
- Prepared one18request runtime-only CUDA API smoke without query_id or relevance metrics;
  not yet claimed executed. Commit first, then smoke, then external/controller sequentially.
- Verified full CPU suite702passed/6optional skips/2existing warnings; Ruff entire repo
  passes. Web21tests and production build pass locally on Node24.21.0 (CI Node22 not run here).
  Full external/API measurements remain pending; no learned advantage/novelty claim.

### 2026-12-18 — NC10 failed at CE truncation; NC11 blocked correctly

- Both supervisors4508/8308 and compute child4534 are absent; GPU has no compute process.
  NC10 state failed/CalledProcessError, NC11 failed/external incomplete. No automatic
  retry occurred: this is not TimeoutExpired. No API measurements or completed domain.
- Both history E5 corpus/query passes completed before CE only_second tokenization
  failed on an over-budget query.178embedding chunks retained, not new quality evidence.
  Inventory experiments/results/nc10_external_failure_v1.json binds terminal logs/status.
- Source freeze ended. User authorizes proceeding with listed follow-ups. Prepare NC12
  explicit longest_first pair-truncation variant and adaptive HTTP integration with exact
  model/policy bindings; preserve old failed roots. New inference requires committed
  protocol and verified cache identities. No test447 reopening or model selection.

### 2026-12-18 — NC11 completion controller actually launched

- PID8308/process group8308 verified alive; state waiting_external, no stages completed.
  Source52e68a7; artifacts/nc11_completion_v1/status.json, pid.json and frozen_inputs.json.
  Launcher/log artifacts/research_nc11_20261218/pid.json and worker.log.
- Original external supervisor4508/compute child4534 remains active on history. GPU
  process check finds only external child; API is not running. NC11 waits for success,
  one explicit TimeoutExpired continuation enabled, then CPU replay → one CUDA HTTP
  measurement → report/matrix/status → guarded commits/push. No old NC9 restart.
- Four preparation commits ff997df/25ffd44/0ef7a4c/52e68a7 pushed origin/main.
  Current numeric outputs remain pending; inspect runtime status before claiming results.
- On user stop cancel/terminate controller8308 AND the separate original4508group;
  if a continuation/API child exists inspect artifacts/nc11_completion_v1/child.json
  and stop that group too. Controller handles SIGTERM and its active descendant group.

### 2026-12-18 — NC11 sequential completion prepared and CPU reproducibility checked

- User authorizes all completion steps in order, preserving separate commits after
  meaningful points. Active NC10 external GPU evaluation remains first; no concurrent
  GPU workload has been started. NC11 protocol docs/nc11_completion_protocol.md.
- New controller waits for successful external completion, verifies saved ranks/logits
  and pooled contrasts on CPU, then measures shipped HTTP fast/global_fused/var_ce on
  CUDA at concurrency1/2. Adaptive routing is not exposed HTTP and remains unmeasured.
- Explicit --continue-timeout-once permits one logged cache-validating NC10 --resume
  only after TimeoutExpired; no quality selection or source/model changes. Another
  failure, user stop, cancellation, occupied GPU or input drift blocks later work.
- Runtime controller root artifacts/nc11_completion_v1; launch only after committing
  the clean checkout. Check its actual PID/status/log before claiming it is launched.
  Successful verification/API/report/matrix/status receive separate guarded commits;
  original remote/branch/ancestry/file allowlist checked before push, unrelated work
  blocks remote publication. Stop controller AND the separate original NC10 group.
- CPU-only NC9 replay executed again:12checkpoints/4908query traces,12size-step and
  7router contrasts match saved results. Full CPU suite693passed/6optional skips,
  2existing warnings; Ruff entire repository passes. No new FC/test447 inference.
- Evidence matrix and reproduction/defense checklist docs/thesis/evidence_matrix.md;
  native valid-time data acceptance docs/native_valid_time_acceptance.md. These
  consolidate audited evidence and expose the gap; no new native-label dataset or
  historical-applicability benchmark result is claimed. Final NC10/API still pending.

### 2026-12-18 — NC10 external variant launched

- Supervisor4508 launched after c2d9d3d push; actual status
  artifacts/nc10_external_v1/status.json running/current_domain history verified.
  PID/log: artifacts/research_nc10_20261218/pid.json and worker.log; domain log
  artifacts/nc10_external_v1/history.log already records completed sparse queries.
  This is the explicitly authorized new BM25S variant, not revival of cancelled NC9.
- Neural stages use CUDA sequentially after sparse retrieval. Index full-build72s,
  query pilot successful; full-domain quality and final runtime remain unmeasured.
 1hour per domain limit; successful domain and pooled numeric exports receive guarded
  separate local commits automatically. No old finalizer is running.
- Freeze NC10 runner/protocol, original external helpers, src, model/data/index inputs
  until completion/stop. Documentation-only updates are safe. Resume is explicit,
  hashes verified, partial directories archived; never silently overwrite original runs.
- Completed NC10 points and thesis updates already committed separately.685tests pass,
  6optional skips. Native valid-time benchmark still pending suitable published labels;
  software temporal contracts and TimeQA year sensitivity are separate evidence.


### 2026-12-18 — NC10 authorized, completed diagnostics and new external variant prepared

- Latest user explicitly authorizes all six recommendations and commits after each
  meaningful point, superseding earlier stop for this new cycle. Original stopped NC9
  attempt and finalizer remain unchanged/cancelled. New protocol docs/nc10_protocol.md.
- SQLite streaming/tie-preserving search, deadline and durable cache added;2tests pass.
  Real3query runtime pilot timed out at5s each. No claimed SQL speedup or quality result.
- BM25S0.3.17/PyStemmer3.2.1 new variant passes preflight: history356493document index
  built72.24s, peak RSS6198296KiB; three queries.026s. Recipe differs from SQLite and
  official TEMPO. Corpus/index files remain ignored, hashed; requirements pinned separately.
- CUDA semantic/risk development diagnostic complete, same275/134split: all four
  corrected intervals include0. No superiority established. See docs/nc10_router_report.md
  and experiments/results/nc10_router_v1.json. One pre-metric provenance-check failure
  preserved; corrected binding to NC9 frozen teacher source, rerun in separate v2root.
-15temporal/KB software contract tests pass, empirical native valid-time performance
  remains open. Thesis chapter6/conclusion/defense QA incorporate NC9 and NC10 scope.
- New external executor prepared with isolated bounded indexing, mmap, per-query cache,
  chunked CUDA embeddings, progress logs, explicit resume and per-domain commits.
  Root artifacts/nc10_external_v1, runtime1hour per domain, new source/recipe disclosed.
  Check runtime status before claiming launch/completion. No complete external scores yet.
- Full suite685passed/6optional skips/2existing warnings. Ruff passed. Completed points
  committed separately. No FC/test447 rerun, paid APIs or large new model downloads.


### 2026-12-10 — user stopped external CPU run; publish available work now

- Latest direct instruction cancels the slow CPU run and requests immediate commit/push.
  External supervisor12472/child13452 and deferred finalizer14638 process groups were
  terminated and verified absent. Finalizer cancellation flag remains; no delayed
  neural stage or automatic publication can start. Do not restart without new user direction.
- External stopped20:00:08UTC/23:00:08Moscow during history BM25 query processing.
  Corpus index/document IDs retained outside Git; no completed domain or exported sparse
  query ranks, no external neural inference or full external quality metrics. Status
  artifacts/nc9_external_v1/status.json stopped_by_user; finalizer status cancelled_by_user.
  Small public inventory experiments/results/nc9_external_terminal_v1.json preserves limits.
- NC9 is complete6/6trajectories/12checkpoints, elapsed4249.77s. Full CPU replay verifies
  all4908query traces,12size/step and7router contrasts. Numeric result and verification
  exports: nc9_matched_steps_v1.json / nc9_verification_v1.json under experiments/results.
  Report docs/nc9_completed_results.md. All six matched-update size intervals include0;
  all three full-data step-increase intervals positive, seven router intervals include0.
- Combined source freeze ended. Source unchanged. No jobs resume automatically; native
  valid-time capability and fresh external confirmation remain open. Deferred commit
  instruction is superseded by immediate manual publication of available verified work.
- Final validation: `uv run pytest -q`681passed/6optional skips/2existing warnings;
  targeted Ruff passed. Stop/PID checks and source/artifact/metric replay passed.


### NC9 terminal verification and authorized publication

- NC9 finished6/6, external state `stopped_by_user`.
  Both queues terminal; source freeze ended.
- Frozen inputs/artifact hashes, per-query metrics and conditional aggregate contrasts
  verified on CPU; see docs/nc9_completed_results.md and nc9_verification_v1.json.
- Raw data/weights excluded; no new neural inference.
  Native valid-time capability remains open.

### 2026-12-10 — user authorized deferred commit/push after queues end

- Latest direct instruction: commit and push when finished. Local one-shot finalizer
  prepared at experiments/finalize_nc9_after_runs.py, tests/test_nc9_finalizer.py.
  No new experiment/expensive inference. NC9 verifier already replayed12checkpoints,
  4908query traces,12size/step and7router contrasts successfully.681tests pass/6optional skips.
- Watch command: `.venv/bin/python -u experiments/finalize_nc9_after_runs.py --watch --publish`.
  Actual runtime state will be artifacts/research_nc9_20261210/finalizer/status.json;
  PID is saved in artifacts/research_nc9_20261210/finalizer_pid.json, general log
  finalizer_worker.log in the same research directory. Check those files before
  claiming it is active or published; preparation alone is not a successful push.
- Wait for both terminal states; verify frozen inputs, per-query metrics, corrected
  contrasts and completed external domains, run full pytest, generate explicit complete
  or incomplete report, commit NC9/external/report separately, push origin/main.
  External failure must be recorded as incomplete, never a successful confirmation.
- Only exact task file allowlist may be staged. HEAD/branch, staging, other changes,
  input hashes and push destination guarded; no force push, reset, auto merge or stash.
  Do not modify HEAD or listed publication files while it waits without cancelling
  and reconfiguring it. Intentional pending task files remain uncommitted until then.
- On a new user stop: stop/cancel this finalizer ALSO, alongside both research queues.
  Cancellation flag artifacts/research_nc9_20261210/finalizer/cancel prevents pending
  publication; terminate its process group if already verifying/publishing. No automatic
  publication on stopped_by_user. Existing source freeze for external evaluation holds.


### 2026-12-10 — NC9 and external confirmation queues active

- NC9 supervisor10559 remains active, first2/6trajectories finished, third400/seed1730
  reachedstep200/388atlatest check. Started16:49:05UTC/19:49:05Moscow. Main status
  `artifacts/nc9_matched_steps_v1/status.json`, general log
  `artifacts/research_nc9_20261210/worker.log`. Automatic target-stability and feature
  ablation analyses execute after all six successful trajectories. No pooled result yet.
- External supervisor12472 launched afterdb69215push, started17:19:02UTC/20:19:02Moscow.
  Status `artifacts/nc9_external_v1/status.json` verified waiting_for_nc9/jobs empty;
  log `artifacts/research_nc9_20261210/external_worker.log`. GPU not shared: external
  queue waits for successful NC9 completion, freezes Company-only router weights,
  then sequentially runs history/hsm/politics. Stop on failure/drift. Wait cap2hours,
  execution cap3hours AFTER dependency finishes; neither cap is a measured ETA.
- Both supervisors are separate process groups; if user requests stopping research,
  stop BOTH queues, including current child group, and preserve partials. Do not let
  the waiting external queue resume after an intentional stop of the training queue.
- Combined source freeze lasts until BOTH queues finish/stop. Keep src, NC9 and
  external drivers/helpers/protocols/plans, original R3/NC8 configs, raw data and group
  plan unchanged. Current source SHA34d387a623e54c303d2b630ef231651988937700edbef1f5fa28220972402362.
  Documentation/status-only updates are safe. No further GPU jobs automatically follow.
- All679tests pass/6optional skips; raw data stays ignored. Completed audits/year
  probe are committed; primary external retrieval outcomes remain unmeasured. Native
  valid-time benchmark capability is still open; auxiliary year sensitivity is separate.


### 2026-12-10 — external confirmation pre-launch validation complete

- Full suite679passed/6optional skips/2existing warnings. Added CPU domain contract
  with100synthetic documents and fake neural models: all12methods execute, pre-deep
  decisions and rankings precede metric access, all artifact hashes validate. Corrected
  external adapter's constructor symbol to existing PortableE5 before real inference.
  Targeted Ruff and model/data/group plan replay with50independent metric cases pass.
- First two NC9 trajectories completed; third400/seed1730 active. Fixed full1241/
  seed1729 control reproduces original N1 checkpoint bytes, all409global rankings and
  all CE logits exactly (max difference0). Export `nc9_control_parity_v1.json`.
  This verifies trajectory preservation across intermediate evaluation, not the result
  of the full size/seed study. No adaptation based on external retrieval outcomes.
- External code/protocol/plan are ready for a detached wait queue; record actual PID
  and status after launch. Execution remains sequential after NC9, max3hours after wait.


### 2026-12-10 — NC9 running, external audit and temporal probe verified

- NC9 supervisor10559 launched16:49:05UTC/19:49:05Moscow aftere628ab0 push.
  `artifacts/nc9_matched_steps_v1/status.json`, general log
  `artifacts/research_nc9_20261210/worker.log`. First trajectory400/seed1729 completed
  both126/388checkpoints; second full1241/seed1729 reached388and checkpoint scoring.
  All six trajectories must finish before CPU router/ablation aggregation. No aggregate
  result yet. Freeze its src/driver/helper/protocol/config/plan, no competing GPU jobs.
- User explicitly approved1.19GB TEMPO download. All9files downloaded and pinned
  sizes/SHA256 verified. Audit export `nc9_tempo_audit_v1.json`:1101queries/1097groups,
  753705documents,0new queries linked to prior-exposure components under existing
  exact/template/char3>=.90/shared-evidence grouping. Structural independence only;
  no semantic/global-pristine claim. No retrieval inference yet. Raw group plan ignored
  `artifacts/research_nc9_20261210/tempo_group_plan.json` hash bound in export.
- TimeQA audit:320articles,40selected,160queries/178exact answer spans. from/end are
  character offsets; native valid-time labels not observed. Train-only year probe
  preregistered0a7132a: nDCG.473935 vs.304452 after year removal, delta+.169482
  95%article-group interval[+.119593,+.220985];73wins/13losses/74ties. Full160query
  metric/interval CPU replay matched. Within-article answer-anchor diagnostic only;
  not official QA evaluation or native applicability proof. Single strict date pair
  fails simultaneous top1 correctness; retained. See nc9_timeqa_year_probe_results.md.
- External protocol/code/model pins prepared as784ffa3: frozen three-contrast family,
  zero/tuned dense/hybrid, two CEs, fixed prefixes and train-only learned/simple routing.
  Metric-level sklearn parity50cases passed. Disk FTS5 contract tests pass. External
  queue must wait for successful NC9 completion;3hour execution cap after wait, not ETA.
- Full suite678passed/6optional skips/2existing warnings; targeted Ruff passed. Raw
  corpora/weights/logits stay outside Git. Separate native valid-time benchmark remains open.


### 2026-12-10 — NC9 five follow-ups authorized, preflight complete

- Latest user explicitly authorized all five follow-ups. Protocol `docs/nc9_protocol.md`:
  matched-update CE intervention, target stabilization, feature ablations, independent
  external evaluation gates, historical applicability/harm audit. FC/test447 untouched.
- Prepared six CUDA trajectories: fixed full1241 vs FIRST NC8 subset400, three
  optimization/mining seeds, checkpoints126/388 with common388step schedule/warmup38.
  Plan `configs/experiments/nc9_matched_steps_v1.json`; training-only preflight verified
  each fit/score boundary and full-width pools (1006/3099examples), no new inference.
- Automatic follow-up CPU analyses compare six frozen Ridge policies (single/mean
  targets ×generic/no_temporal/full), training275/score134queries in disjoint groups
  within existing409CE-heldout development queries. No HPO or score-label calibration.
  Quality/cost proxies and all seven primary contrasts retained, no superiority promised.
- Four focused CPU tests passed; Ruff passed. GPU launch requires clean committed
  protocol/code/plan. Estimated70–95min,120min cap. No GPU result claimed at this entry.
- Full pre-launch suite:670passed/6optional skips/2existing warnings (`uv run pytest -q`).


### 2026-12-10 — NC8-C completed and verified

- All six CE jobs finished with returncode0 at16:26:05UTC/19:26:05Moscow,
  elapsed2127.20s. Worker exited; GPU idle. Source freeze ended. Prior running entries
  are historical. Status `artifacts/nc8_ce_size_v1/status.json` finished.
- Export `experiments/results/nc8_ce_size_v1.json`, report
  `docs/nc8_ce_size_results.md`. Same409queries/399groups and shared1241query full
  reference. Full nDCG.339307 versus400query subsets.301678–.304803 and800query
  subsets.324258–.331154. All three400query contrasts have positive99.1667%intervals;
  one of three800query contrasts does, two include0. All retain per-query regressions.
- Source/protocol/plan/config match74055fb; reference and all six new artifact hashes,
  CUDA profiles and2epoch/no-drop schedules verified. Full CPU replay from saved logits
  reproduced2454rankings, per-query metrics, six intervals and sign tables. Targeted
  NC8 tests3passed; unchanged source last full suite666passed/6optional skips.
- Conditional development CE-size evidence only: shared queries/reference, composition
  and step-count effects; no new final/transfer/valid-time or learned-router advantage
  claim. External dataset/protocol gates in NC8 report remain open.


### 2026-12-10 — NC8-C CUDA queue running

- Protocol/audit/driver and label-free group plans pushed as74055fb; source unchanged
  SHA34d387a623e54c303d2b630ef231651988937700edbef1f5fa28220972402362.
  Supervisor8957 started15:50:37UTC/18:50:37Moscow. Log
  `artifacts/research_nc8_20261210/ce_worker2.log`, status
  `artifacts/nc8_ce_size_v1/status.json`. First subset1729_n400 training reached
  epoch1 step40/63; GPU~90%/~6GB. No completed new result at this entry.
- First launcher used resolved system Python and failed before plan/run creation,
  no fit/inference occurred. Original failure log preserved asce_worker.log; restarted
  using absolute venv interpreter. Same committed protocol, no outcome-based change.
- Sequential six CE fits;35–50min estimated,90min hard session budget. Stop on
  failure/drift. Autoexport after six successes; preserve all partials on failure.
  Freeze src, NC8 driver/helper/protocol/plan and R3 config while active. No competing
  GPU jobs, reserved TEMPO/FC queries or paid calls. Documentation updates are safe.
- Literature supplement: Re3 ACL2026 is relevant prior art for temporal/conflict
  filtering and explicitly discusses historical-query limitations. Public GitHub API
  for its linked cjwyv/Re3 returned404; availability/schema not established, not proof
  the repository does not exist. See nc0_related_work_ru and nc8_re3_access_v1 export.


### 2026-12-10 — NC8 authorized and first diagnostics executed

- Latest user explicitly authorized all five strengthening workstreams, superseding
  earlier NC7-only stop boundaries. Umbrella protocol committed before public source
  audit as fa25b6e; NC7/FC evidence remains unchanged.
- Public cards/metadata/pinned MRAG and TEMPO evaluator source audited read-only.
  `experiments/results/nc8_source_audit_v1.json` records revisions, hashes and limits.
  TempRAGEval CSV returned HTTP401: no rows read, approved access question pending.
  Reserved TEMPO history/hsm/politics query rows remain unopened. No paid judge or
  large corpus/model download; external evaluation/valid-time capability still open.
- CPU retrospective target/power diagnostic completed:
  `experiments/results/nc8_saved_diagnostics_v1.json`, report
  `docs/nc8_evidence_report_ru.md`. 815 same train queries, target sign agreement
  .81227, mean absolute change .04930; size/composition/E5/CE effects confounded.
  Planning scenarios use 1223 old queries/1197 groups; external variance unverified.
- NC8-C protocol, deterministic six group-subset plans and GPU driver prepared.
  Same409score queries/pools, CE fits400/800 ×3selection orders, common1241reference.
  CPU fusion parity409/409 verified. Must commit and pass checks before launch.
  No new GPU result or external/valid-time success is claimed by this entry.
- Validation: `uv run pytest -q` 666 passed/6 optional skips/2 existing warnings;
  targeted Ruff checks passed. After artifact-verification export addition, targeted
  three NC8 tests passed again. Full-reference fusion CPU parity409/409 verified.


### 2026-12-10 — NC7 completed after authorized continuation

- Continuation finished07:28:17UTC/10:28:17Moscow. All3remaining jobs returned0;
  seven original pairs reused, all10pairs now complete. GPU idle, worker exited.
  Current status `artifacts/nc7_resume_20261210_v1/status.json` finished; old stopped
  attempt and snapshots remain unchanged as historical evidence.
- Aggregate `experiments/results/nc7_nested_replication_v1.json`, report
  `docs/nc7_nested_replication_results.md`:815queries/798groups from two procedural
  outer blocks. Source/addendum/driver/resume manifest hashes verified, final3pair
  checkpoint/prediction/outcome hashes and3/2epoch schedules verified. Full pooled
  CPU replay exactly reproduces aggregate, including all4primary corrected intervals.
- Forest-full minus Ridge:cap25−.001185,98.75%CI[-.006347,+.003791];
  cap50−.003597[-.008728,+.001134]. Versus own histogram-random expectation:
  −.000083[-.004007,+.003830],−.000746[-.004969,+.003271]. All intervals include0;
  superiority unestablished, not evidence of equivalence or absence of all routing signal.
- Actual pair budgets differ. Cached prefix quality only; no new selective-K latency,
  no fresh independent confirmation or valid-time/novelty claim. No new final447/
  validation/transfer/TEMPO inference. Original7pairs and interrupted E5 preserved.
- Source freeze ended. No further experiment is authorized automatically; keep remaining
  valid-time/overlap-power/fresh-evaluation tasks open. Before continuation663tests/
  6optional skips passed; final validation here was artifact hashes and CPU replay.

### 2026-12-10 — NC7 continuation running on GPU

- Addendum/driver/tests committed and pushed asa76c7be before execution. Supervisor
  PID1558, child1566; log `artifacts/research_nc7_resume_20261210/worker.log`, ACTIVE
  status `artifacts/nc7_resume_20261210_v1/status.json`. Original stopped status is
  historical and remains unchanged to preserve its committed hash.
- Started06:28UTC/09:28Moscow. Reused7complete pairs and verified final E5; current
  outer2/inner2 CE restarted from pinned base for2epochs. Observed epoch1 step40/194,
  GPU100%/~5GB total. No new completed pair/outcome at this entry.
- Expected around1hour (roughly10:25–10:35Moscow); continuation cap75minutes around
  10:43Moscow. Remaining inner3/outer follow automatically, then same815query pooling.
- Freeze src, continuation driver/addendum/configs while running; no competing GPU
  jobs. Documentation-only updates safe. Do not start new experiments beyond completion
  of these3remaining pairs. Original artifacts and first-block evaluation retained.

### 2026-12-10 — user explicitly authorized NC7 continuation

- Latest direct instruction resumes NC7, revoking its earlier stop. Only the remaining
  three pairs are in scope; no new model search or independent experiments.
- `docs/nc7_resume_protocol_20261210.md`, `experiments/resume_nc7_20261210.py`:
  verify7completed pairs and first-block evaluation against committed inventory.
  Original package source snapshot still34d387a6..., identical to interrupted run.
- Reuse hash-bound final3epoch E5 of outer2/inner2; recovered logs verify epochs1/2/3,
  3097examples/97steps each. CE had no optimizer checkpoint, so restart ONLY that CE
  from pinned base for full2epochs. Then original inner3 and outer pair from base.
- Separate ignored `artifacts/nc7_resume_20261210_v1`, config changes artifact root only;
  old attempts/stop snapshots retained unchanged. Read-only references reuse inner0/1
  and lexical cache. After3successes pool original outer1 plus completed outer2.
- Estimated about1hour; separate continuation cap75minutes. Original hypotheses,
  seeds/splits/thresholds/correction unchanged; explicit interruption provenance in export.
  No new validation/test447/transfer/TEMPO inference. GPU not launched at this entry.
- Validation663passed/6optional skips/2existing warnings; Ruff/format/diff passed;
  targeted6resume/nested tests and actual7pair hash/E5-history verification passed.

### 2026-12-09 — all stages stopped by explicit user request

- User requested stopping stages. NC7 supervisor2831 and active CUDA child5558 were
  terminated as their verified process group. No research CUDA compute process remains;
  GPU training memory released. Do not restart or launch further stages automatically.
- Status `artifacts/nc7_nested_replication_v1/status.json` now stopped_by_user,
  stopped11:23:55UTC/14:23:55Moscow. Original status preserved as
  `status_before_user_stop.json` in the same ignored directory.
- Seven complete pairs retained: all5outer1 jobs, outer2 inner0/inner1. Eighth pair
  outer2/inner2 interrupted; partial checkpoints/logs retained. Last2jobs not started.
  Pooled NC7 study incomplete; no complete aggregate or generalization claim.
- Source freeze no longer active because queue stopped. Preserve all artifacts;
  resumption requires a new explicit user instruction and inspection of partial state.
- Saved descriptive first-block export `experiments/results/nc7_outer1_descriptive_v1.json`
  and `docs/nc7_outer1_descriptive_report.md`:411queries/399groups,12policies.
  Both full Forest-minus-Ridge95% intervals include0; these are per-fold descriptive,
  not the unavailable pooled primary family. Actual pair costs differ, no latency claim.
- Inventory `experiments/results/nc7_interrupted_manifest_v1.json` binds hashes of
  all7complete pairs and the interrupted pair's saved E5 checkpoint. Raw weights/text/
  per-query artifacts remain ignored. Model/decision/coverage/checkpoint checks and
  CPU replay of12means/random intervals passed without new training/GPU inference.

### 2026-12-09 — NC7 long GPU queue launched, results pending

- Protocol/source/configs/plans/resource audit committed and pushed as4d6f25b.
  Supervisor PID2831, first child2838; detached worker log
  `artifacts/research_nc7_20261209/worker.log`, status
  `artifacts/nc7_nested_replication_v1/status.json`. Repeated resource audit matched.
- Started08:25UTC/11:25Moscow. Current first pair outer1/inner0, R2b fit1242/score405,
  training active on CUDA, observed98%/~5.5GB total GPU memory. No completed NC7 outcome.
- Planned10pairs, estimated3h40 (around15:05Moscow); hard4hour worker limit around15:25.
  If slower, timeout preserves partial attempts and marks budget_exhausted, not finished.
  No outcome-driven early stopping, substitutions or HPO.
- DO NOT edit src/driver/protocol/configs/plans while active; all hashes guarded before
  and after each job. Avoid competing GPU experiments. Documentation-only handoffs safe.
- Automatic after10successes: aggregate `experiments/results/nc7_nested_replication_v1.json`
  and `docs/nc7_nested_replication_results.md`. Verify checkpoints/decisions/per-query
  comparisons after finish before scientific claims. No new final/external test exposure.

### 2026-12-09 — NC7 nested nonlinear-gain replication prepared

- User authorized3–4hours GPU research. `docs/nc7_nested_replication_protocol.md`:
  outer indices1/2 of original grouped5folds,4inner each,10fresh E5+CE pairs from pinned
  bases, final epochs3/2. No official validation/test447/transfer/TEMPO inference.
- Original index0 plan regenerates identically. New outer411+404=815queries/798groups,
  disjoint between blocks. Training-only resource audit
  `experiments/results/nc7_resource_plan_v1.json`: estimated13194s/3h40 from actual
  N1 time/example and score-query times,90s setup buffer/job; hard worker cap4hours.
- Optional frozen `--budget-model` binds to plan before outer training and serializes
  decisions from pre-deep features BEFORE first expensive CE score. Six gain models:
  Ridge/RandomForest ×full/no_temporal/generic, caps25/50. Forest128trees/depth6/
  min_leaf20, fixed seed1729, no HPO; JSON portable/sklearn parity required.
- Four pooled conditional98.75% development contrasts (forest-full vs Ridge and own
  histogram random,2caps), per-fold/feature95% descriptive. Report actual pair drift,
  no matched-latency claim; cached prefix quality only. All outcomes retained.
- Timeout/failure/drift retains partial outputs; no completed pooled export if incomplete.
  Historically exposed train data, procedural holdouts, not new independent confirmation.
  No new GPU outcome yet at this preparation entry. Validation661passed/6optional skips/
  2existing warnings; Ruff/format/diff passed; targeted27passed.

### 2026-12-08 — NC6 cost pilot finished and verified

- Finished18:50UTC/21:50Moscow, about14minutes,8232GPU operations. Worker9735 exited,
  status finished. GPU idle; source freeze2525759 complete, launch history below retained.
- `experiments/results/nc6_latency_cost_v1.json`, `docs/nc6_latency_cost_report.md`:
  length-cost outerMAE1.032/4.365/10.428/17.573ms vs static2.723/12.192/27.684/50.216
  forK10/25/50/100. Lower observed error, not an unbiased cost predictor/budget guarantee.
- Length25/50 replay nDCG.323352/.327762,mean CE+fusion37.218/94.666ms;
  static.320794/.327631,38.737/91.809ms. Targets train-only40.662/96.301ms.
  Quality deltas+.002557,97.5%CI[-.000484,+.006656],+.000131[-.002293,+.002738];
  advantage unestablished. Actual costs differ; no matched-latency superiority claim.
- Protocol/manifest/policy and5trace hashes verified,8232trace rows. Complete CPU replay
  of policy arms/cost errors/paired intervals exactly matches aggregate. Outer ranks
  match cached prefix replay1632/1632, max logit drift5.722e-6.
- Trace replay excludes features/router/fast/API, NOT live adaptive latency or fresh
  independent confirmation. No validation/test447/transfer query inference or new
  encoder/CE fitting. Frozen NC2 gain model, train-only cost fit/calibration.
- Before launch657tests/6optional skips, Ruff/format passed; after finish hash/coverage
  and CPU replay checks. Next remains valid-time/overlap-power/fresh evaluation; any
  live latency-aware-policy run needs a separate frozen overhead/control protocol.

### 2026-12-08 — NC6 GPU cost collection launched

- Protocol/code/tests pushed as2525759 before launch. Detached worker PID9735,
  log `artifacts/research_nc6_20261208/worker.log`; status
  `artifacts/nc6_latency_cost_v1/status.json`. Started18:36UTC/21:36Moscow.
  Observed collecting inner0,80/409queries, CUDA95%/~5.8GB process+display memory.
- Four inner OOF folds collected sequentially; then cost fit/frozen outer decisions,
  fresh outer408 costs and automatic aggregate export. No new NC6 outcome yet.
  Estimated15–20minutes for8232timed operations from previous sweep speed, not deadline.
- Do NOT edit src/protocol or the frozen NC2 fit while running; worker guards hashes.
  Do not launch competing research GPU jobs. Documentation-only updates are safe.
  Auto export `experiments/results/nc6_latency_cost_v1.json`; failed attempts retained.
- NC5 committed results5e8a628; current NC6 evidence is pending, not proof of better
  routing. Cost trace replay excludes feature/router/fast/API time; do not describe
  it as measured live adaptive-policy latency or fresh independent confirmation.

### 2026-12-08 — NC6 latency-cost pilot prepared

- NC5 results/report committed and pushed as5e8a628. No active NC5 job.
- `docs/nc6_latency_cost_protocol.md`, `evaluation.latency_cost` and
  `routing.latency_cost`: collect inner1650 OOF actual GPU CE+fusion costs for4K,
  fit length-only Ridge log-cost forecasts and calibrate predicted-time penalties
  against inner measured fixed25/50 means. NC2 full gain model remains frozen.
- Freeze outer choices before collecting new outer408 cost outcomes. Compare length
  forecasts/static mean costs/old NC2 pair policies/fixedK/random histogram controls
  by fresh per-query trace replay. Total8232new timed operations; one sweep/fold.
- This is post-fast CE+fusion cost replay, NOT live adaptive latency or fresh efficacy
  confirmation. Feature/router time excluded; actual cost drift explicitly reported.
  No encoder/CE fitting; query inference restricted to N1train, excluding validation,
  test447 and transfer queries.
- Validation657passed/6optional skips/2existing warnings; Ruff/format/diff passed.
  Tests cover cost-based choices, predicted-budget monotonic calibration, portable
  regression, feature whitelist, trace coverage and freezing without outer cost access.
  New GPU outcome not yet measured at this preparation entry.

### 2026-12-08 — NC5 complete,3/3CUDA jobs verified

- Finished17:45:54UTC/20:45:54Moscow, about61minutes; all3returncode0. Status
  `artifacts/nc5_record_exclusion_v1/status.json` finished. GPU idle, queue inactive;
  historical launch entry below retained. Source freeze167682a preserved.
- Export `experiments/results/nc5_record_exclusion_v1.json`; final report
  `docs/nc5_record_exclusion_report.md`. Strict selected epochs2/3/3.
- Hybrid strict-minus-A0:1729−.012369,98.33%CI[-.024602,-.001395];
  1730−.006995[-.020315,+.006750];1731+.018521[+.004389,+.032983].
  Mixed effects: no universal strict or A0 benefit for final hybrid established.
- Strict-minus-no-quota hybrid−.005167/−.004470/+.001026; all descriptive95% intervals
  include0. Secondary dense strict-minus-A0−.050469/−.046879/−.022165,95% below0;
  not a new corrected primary family or proof of temporal skill.
- Protocol/summary/per-query/selected-checkpoint hashes verified; all12 paired nDCG
  means/intervals exactly replayed from raw outputs on CPU,495queries/contrast.
  No new test447/transfer inference, no selection/refit. Shared historical validation.
- No active source freeze now. Remaining branches: valid-time labels, overlap/power
  and fresh evaluation; new latency-aware policies need train-only cost targets.

### 2026-12-08 — NC5 sequential GPU queue launched, results pending

- Code/protocol/configs/preflight pushed as167682a before launch. Detached supervisor
  PID7510, worker log `artifacts/research_nc5_20261208/worker.log`; status
  `artifacts/nc5_record_exclusion_v1/status.json` running seed1729, child7519.
  All3 repeated CPU audits match committed preflight exactly; first child entered
  fit1868/internal-dev190/validation495 preparation. Seeds1730/1731 pending.
- Started16:45UTC/19:45Moscow. Approximate queue duration60–75minutes based on previous
  full3epoch3seed study; not a deadline or measured current completion time.
  Raw per-seed logs/checkpoints ignored; auto aggregate export only after3successes.
- Do NOT edit src/queue/protocol/configs while running; worker guards their hashes.
  Do not launch competing research GPU jobs. Documentation-only handoffs are allowed
  because they do not alter source snapshot. Preserve failed attempts, never overwrite.
- No completed NC5 neural quality yet; training-only zero-exposure audit is complete.
  After finish verify all summaries/checkpoints/per-query deltas and write final report.

### 2026-12-08 — NC5 complete record-exclusion preflight verified

- `docs/nc5_record_exclusion_protocol.md`,3CUDA configs and opt-in
  `FinetuneConfig.exclude_record_siblings` (defaultfalse): blocks source-record IDs
  and normalized text aliases in mined negatives AND other examples' InfoNCE columns.
  Own positives remain unmasked. Historical default mining/loss behavior unchanged.
- Train-only preflight completed all3seeds×3epochs: same ordered query-positive
  support,7negatives/example,4667/4638/4603examples,146/145/144batches per epoch.
  No-quota retains792–911unmasked sibling/alias roles per epoch; strict0 throughout.
  Export `experiments/results/nc5_record_exclusion_preflight_v1.json`; report
  `docs/nc5_record_exclusion_preflight_report.md`. No NC5 quality result yet.
- Sequential supervisor `experiments/run_nc5_record_exclusion.py`: repeats committed
  audit before training, verifies old controls/checkpoints, freezes full3epochs and
  internal-dev-only selection. Aggregate exports after3successes, stops on drift/failure.
- RocketQA/GISTEmbed primary-source abstract/metadata reviewed, links/limits in report.
  Negative filtering is existing work; siblings are not automatically false negatives,
  source membership is not verified ancestry or applicability. No novelty/temporal claim.
- Validation before launch:652passed/6optional skips/2existing warnings; targeted
  suite27passed, Ruff/format/diff passed. Added loss-mask propagation test passed.

### 2026-12-08 — NC4 live budget/feature overhead measured and verified

- Frozen source/protocol e6828dc pushed before launch. CUDA command returned0,
  status finished/6528requests,16:27:02UTC/19:27:02Moscow. Two408-query sweeps,
  eight arms; no validation/test447/transfer query inference or training.
- Original E5/sparse/RRF preparation28.07s reconstructed exact full fast pools,
  feature max drift0 and exact NC2 decisions. E5 released before R3 measurements.
  Learned requests recompute all original pre-deep features and choose K before CE.
- `experiments/results/nc4_adaptive_latency_v1.json`, `docs/nc4_adaptive_latency_report.md`:
  full25/50 nDCG.321624/.327484, mean pairs24.044/48.578,
  post-fast mean47.53/96.88ms,p95 149.05/237.84ms. Fixed25/50/100 means
  41.68/98.83/207.15ms; nDCG.322139/.330689/.334494. No established Pareto advantage.
- Feature means2.766/2.748ms; router means.070/.069ms. Full-minus-seeded-shuffle
  quality+.002717,97.5%CI[-.003647,+.008866] and+.002904[-.004380,+.010716],
  advantage unestablished. Pair matching is not latency matching; timing deltas'95%
  intervals also include0. Reused development, fixed models; no new confirmatory claims.
- All6528 ranks match cached replay; each arm's408 repeated ranks match. Original
  inputs/model/source/protocol and4raw hashes verified; independent trace coverage,
  mean component replay and additive timing consistency checked. Peak allocated1.50GiB,
  reserved3.53GiB after warmup. Fast retrieval/API excluded from timing.
- Remaining research: true sibling-exclusion/common-support, valid-time labels and
  overlap/power/fresh evaluation; any latency-aware retraining needs train-only cost
  targets and a separate protocol, not tuning against outer408.
- Validation:644passed/6optional skips/2existing warnings; Ruff/format passed.

### 2026-12-08 — NC4 live frozen-budget timing protocol ready

- `docs/nc4_adaptive_latency_protocol.md` and `evaluation.adaptive_latency` freeze
  two primary NC2 full policies/caps25/50, seeded histogram-preserving shuffled controls,
  fixed25/50/100 and fast0. Two408-query sweeps,6528measured operations after warmup.
- Reconstruct original E5/sparse/RRF fast inputs in setup; require original full-pool,
  feature tolerance and frozen-decision parity. Release E5 before R3 timing. Learned
  requests recompute real text/time/version features, then choose K before scoring CE.
- Measures post-fast feature/router/CE+fusion overhead, not complete search/API.
  No training, final-test/validation/transfer inference, new independent evidence or
  outer-driven model choice. GPU result not measured at this preparation entry.
- Validation:644passed/6optional skips/2existing warnings; Ruff/diff passed. Targeted
  fake-CE tests cover true K0 skipping, feature-before-CE ordering and selected pairs.

### 2026-12-08 — NC3 selective-K GPU measurement complete

- Frozen source/protocol e86a5c2 pushed before launch. CUDA command returned0;
  status finished/3264requests. N1 outer408queries×4prefixes×2sweeps, resident R3 only.
  Completed15:55:33UTC/18:55:33Moscow; no validation/test447/transfer inference or training.
- `experiments/results/nc3_selective_k_v1.json`, `docs/nc3_selective_k_report.md`:
  K10/25/50/100 mean CE+fusion ms14.79/41.23/97.88/205.41;
  p50 13.48/37.23/90.25/193.64; p95 22.98/76.82/186.97/344.31.
  nDCG10 .315884/.322139/.330689/.334494. K50 about2.10× faster incremental mean,
  observed quality−.003805 vsK100; no matched-quality claim.
- All3264 full/top10 ranks match cached prefix replay; all408 repeated ranks match
  perK. Max absolute logit drift5.722e-6(K10),1.907e-6(K25),0(K50/100).
  Source/protocol, original inputs/checkpoint, trace/manifest hashes and timing means
  verified. Peak allocated1.50GiB/reserved3.54GiB, after warmup, process scope.
- This is fixed-candidate incremental latency, not complete request/API or adaptive
  policy latency. Historically observed development; do not combine with GFL1/FC
  as matched performance points. Next: frozen live adaptive-K controls/overheads;
  true exclusion/valid-time/fresh evaluation remain open in nc_work_queue.md.
- Validation after run:640passed/6optional skips/2existing warnings; Ruff/format passed.

### 2026-12-08 — NC3 selective-K GPU protocol prepared

- `docs/nc3_selective_k_protocol.md` and CPU-tested
  `temporalproof.evaluation.selective_latency` define4prefixes/2sweeps/408N1 outer
  queries, CUDA FP32/eager/TF32off, batch64/max384. No validation/test/transfer inference.
- Measures independent live CE+fusion increments with resident R3 only, not complete
  requests or adaptive-policy latency. Cached ranks/logits and repeated sweeps checked
  after trace capture; no tuning on discrepancies. Source/protocol frozen before launch.
- Targeted validation21passed; Ruff/diff passed. Result not yet measured at this entry.

### 2026-12-08 — NC2 learned prefix budgets measured,6/6 development arms

- Protocol/code committed and pushed as351578d before fitting. Separate fit/evaluate
  commands returned0; inner1650 targets only, outer408/399groups reused development.
  Portable models and outer decisions persisted before outer outcome access; source,
  protocol, inputs, plan, frozen decisions and K100 rank/quality parity verified.
- `experiments/results/nc2_budget_v1.json`, `docs/nc2_budget_report.md`: full at cap25
  nDCG.321624/24.044pairs; cap50 .327484/48.578pairs. Matched-histogram random deltas
  +.001041,97.5%CI[-.003435,+.005519] and+.001216[-.003952,+.006803]; advantage unestablished.
- No-temporal25 secondary delta+.004687,descriptive95%CI[+.000852,+.008899]; not a new
  confirmatory winner. Generic and no-temporal ablations, all fixedK, random/permuted
  controls retained. No outer-driven refitting/selection, no test447/transfer access.
- No new neural/GPU inference or selective-K latency; next is a separately frozen
  GPU parity/timing study. Remaining full-exclusion/valid-time/fresh evaluation tasks
  remain open. Validation:637passed/6skipped, Ruff passed before the experiment.

### 2026-12-08 — NC2 learned prefix-budget development protocol ready

- Previous completed quota results committed/pushed as5751477.
- `docs/nc2_budget_protocol.md` freezes Ridge gain prediction forK0/10/25/50/100,
  inner1650 fitting/calibration, outer408 reused development evaluation, three feature
  sets and two primary histogram-matched random-expectation contrasts at caps25/50.
- Separate fit/evaluate CLI `python -m temporalproof.evaluation.budget_policy` persists
  outer decisions before reading outer outcomes. No validation/test/transfer access;
  no new neural inference, no selective-K wall-clock measurements yet.
- Validation before launch:637 passed/6 optional skips/2 existing dependency warnings;
  Ruff passed. Result not yet measured at this entry; subsequent entry records outcome.

### 2026-12-08 — full-schedule quota ablation completed and verified

- All3 CUDA jobs finished with returncode0; final export15:06:19UTC/18:06Moscow,
  about61minutes total. Status `artifacts/nc_full_quota_v1/status.json` is finished.
  GPU queue is no longer active; historical launch entry below is retained.
- Aggregate `experiments/results/nc_full_quota_v1.json`; report
  `docs/nc_full_quota_ablation_report.md`. No-quota-minus-A0 hybrid deltas:
  seed1729−.007202,98.33%CI[-.018922,+.004136];1730−.002525[-.014419,+.009266];
  1731+.017496[+.003449,+.031519]. Only third establishes improvement without quota.
  Consistent A0 benefit for final hybrid not established; no equivalence claim.
- Dense secondary deltas−.040659/−.051668/−.016389,95% intervals below0; retain as
  descriptive secondary evidence, not new corrected primary tests or temporal ability.
- New selected epochs2/3/2 versus A0 3/3/1 under the same internal-dev-only selection
  after3 training epochs. Seeds alter split/mining too; shared validation is reused dev.
- Protocol/summary/selected-checkpoint hashes verified; all6 paired means/intervals
  replayed exactly from per-query outputs on CPU. No rerun/model selection/test447.
- Next: learned K controls and separate true-exclusion/common-support study; independent
  evaluation/valid-time capability/selective-K timing remain pending in nc_work_queue.md.


### 2026-12-08 — full-quota GPU queue running; Law consumed as audit/development

- Code/protocol/data-audit/pilot commit `00cc8fe` pushed; GPU supervisor PID2199,
  source snapshot5845dd44..., raw root `artifacts/nc_full_quota_v1`, started14:05UTC.
  Seed1729 running; seeds1730/1731 pending sequentially. Matched preflight passed;
  first job completed CPU Kiwi preparation and zero-shot CUDA encoding, then entered
  gradient-checkpointed CUDA training (GPU100%,~5.8GB observed). No completed result yet.
  Approximate whole-queue duration50–70minutes based on prior runs, not a deadline.
- Status `artifacts/nc_full_quota_v1/status.json`, per-seed logs, auto aggregate export
  after3 successes. Stop on errors/drift; do not edit src/queue/protocol/configs while
  running. Other documentation/standalone audits do not change the pinned src snapshot.
- Role for TEMPO Law committed as `a279c13` BEFORE content access. Pinned files downloaded
  (53,688,293bytes total), hash/size verified; raw Parquet ignored and immutable.
  This consumes Law as audit/development; never call it fresh final test. Other candidate
  domains history/hsm/politics unopened. Original M4.28 reservation/history retained.
- `experiments/audit_nc0_law.py`, config/protocol/report and `nc0_law_content_v1.json`:
  actual43288 documents/35 queries/35 step parents, unique IDs and published qrel/exclusion
  references validated. Machine schema/length/hash audit35 queries/first40 lexical-ID docs.
  Existing text-only cue rules unchanged; query lexical cues32/35, full-day4/35,
  yearless3/35, policy/day0/35. Not target selection or applicability accuracy.
- Exact NFKC/casefold/whitespace overlap with Iota:9 unique document texts,48 Law rows/
  39 Iota rows. No exact query overlap; no exact Company text/query overlap found.
  This neither proves absence of paraphrases nor label leakage. No retrieval scoring,
  model fitting, LLM judge, test447 or new transfer inference in this audit.
- Validation after Law audit:630 passed/6 optional skips/2 existing dependency warnings
  in11.94s; Ruff/format/diff checks passed. GPU queue src fingerprint still matches
  frozen00cc8fe; first seed has reached optimizer step60/146 of epoch1.
- Independent/final evaluation, valid-time capability, true sibling exclusion, learned
  budget and selective-K timing remain open. See `docs/nc_work_queue.md`; don't mark
  the research cycle complete merely because the first pilot has positive deltas.


### 2026-12-08 — new cycle started: initial NC0 and train-only NC1 pilot

- User authorized all research branches; `docs/nc_work_queue.md` keeps unfinished
  temporal capability/true sibling exclusion/learned budget/fresh evaluation/timing explicit.
  No claim that the whole3–4month cycle is complete.
- Added primary-source related-work matrix (`nc0_related_work_ru.md`) including RLT2024,
  Adaptive Re-Ranking, MGCR, score injection, Fusion Tax and TimelyRAG. Generic adaptive
  K/utility/fusion are prior art; version-signal incremental benefit remains a hypothesis.
- Bounded metadata fetches only: current TimelyRAG/TEMPO code and TEMPO data heads equal
  prior pins. HF info partial=false gives1730 main queries; TEMPO Law35, History801,
  HSM/Politics150 each. Only Iota local Parquet found. New query/label/corpus rows unopened;
  counts are not independently audited groups. `nc0_metadata_v1.json`, `nc0_data_audit_ru.md`.
  Metadata/head snapshots and SHA hashes kept; content overlap/rights/power gates pending.
- NC1-P protocol/code committed as `07f276b` before detailed replay. Verified four N1
  inner fold weights/OOF exclusions/hashes;1650 queries1595groups, no outer outcomes read.
  FixedK0/10/25/50/100 nDCG10=.324523/.330276/.335337/.338374/.338097.
  K100 ranks match old N1 exactly. Group95% intervals descriptive/unadjusted, not fresh
  confirmation. Gold-only knapsack upper bound under caps25/50=.368881, not learnability.
  `nc1_cached_budget_v1.json` and report. No new model/GPU inference or latency claim.
- Found semantic limitation in old A1: sibling quota0 still allows source siblings via
  BM25. New full-schedule quota protocol states this explicitly; no total-exclusion or
  pure-valid-time causal claim. Configs keep3epochs/internal-dev selection and only change
  2siblings+5lexical→0siblings+7lexical for seeds1729/1730/1731, reusing verified A0s.
- Preflight on real cached train lexical ranks verified identical positive support and7
  negatives/positive example across3epochs:4667/4638/4603 examples for the three seeds.
  Source-record sibling exposures remain nonzero in no-quota arms, recorded transparently.
  GPU supervisor prepared: `experiments/run_nc_full_quota.py`; source/config drift and
  failures stop it, exports aggregates after all3 successes. Actual launch tracked next.
- Pure budget tests include tail/candidate preservation, K100 formula parity, corrupt
  caches and exact-knapsack versus exhaustive enumeration. Metadata tests prohibit
  partial/revision/domain drift; config tests reject confounded ablations.
- Validation before queue:628 passed/6 optional skips/2 existing dependency warnings
  in16.22s; Ruff/format/diff checks passed; new relative report links verified.
  Old FC/test447/configs/results untouched. New validation in quota study is reused
  development only; no Company test447/transfer inference is scheduled.


### 2026-12-05 — next research cycle planned at the user's request

- Added `docs/research_next_cycle_plan_ru.md`:3–4 month horizon, about8–10 research
  weeks and3–4 weeks reserved for thesis/defense. Core question remains adaptive choice
  of expensive evidence reranking; candidate-pool work is a separately evaluated branch.
- NC0→NC3 cover literature/data/access-history audit, fixed-budget curves, train-only
  nested OOF adaptive-budget learning and frozen fresh evaluation. NC4 is thesis delivery.
  Candidate K grid0/10/25/50/100 is provisional; alpha0.25 initially fixed to isolate budget.
- Included matched fixed/random/shuffled-budget controls, prospective power/decision
  rules, honest noninferiority criteria, GPU timing and negative-result stop/fallback gates.
  No novelty, quality/latency gain, dataset independence or temporal-validity claim made.
- All known Company/test447/validation/transfer and TEMPO Iota exposures remain explicit;
  reserved Law needs access-history/overlap/size/license audit before reliance. No test
  labels or actual CE outcomes allowed as inference-time routing features.
- This plan supersedes immediate thesis-only stage6 as the next-work priority. Historical
  build/results status below is retained. The next requested work is NC0, not automatic
  model training or reopening test447. The user asked to save/push the plan and continue later.
- Documentation-only change; no experiment, download, model/GPU job or parameter change.


### 2026-12-05 — thesis/research plan step5: reproducible web/service builds verified

- Step4 was already pushed as `2967753`; clean/up-to-date verified at task start.
  Implementation committed/pushed as `e14fbe5`. All3 GitHub Actions jobs completed
  successfully: https://github.com/HoshiBatista/adaptive-temporal-retrieval/actions/runs/47562080917
- Found unbuilt frontend importing missing `web/src/lib`: Python's global `lib/` ignore
  had excluded these sources. Added narrow source exception and explicit web node_modules/
  dist ignores. Restored typed API/KB client, JSON wire types, formatting and bounded
  library-backed word diff with a lossless timeout fallback. No new server endpoints.
- Added npm lockfile and exact diff9 dependency. Node22.23.5/npm10.9.11 fresh `npm ci`,
  typecheck,21 Vitest tests, Vite6.4.6 build pass. Two successive same-environment builds
  yielded identical SHA-256 for all4 dist files including map; no cross-platform promise.
  Tests cover error/request IDs, cancellation, queryID0, unknown/historical dates,
  citation IDs, review POST, Korean/whitespace/number diff and abort fallback.
- CI no longer silently skips web without lockfile; Docker web build requires npm ci.
  Both web/nginx and API Docker images actually built successfully on GitHub runners.
  API image smoke passed under `--network none --read-only --tmpfs /tmp`: imports,
  packaged SQLite migration and committed research aggregates. Fixed API context allowlist
  to admit the experiments/results ancestor while excluding other experiment files/data.
- Built Python wheel locally; `experiments/smoke_service_wheel.py` exercises its API away
  from checkout with synthetic SQLite data: health/OpenAPI/research, migration, revisions,
  historical search, review_required and validation errors. The same smoke passed CI.
- Local Docker Desktop daemon/WSL integration unavailable; Windows CLI Compose config
  validation passed. Image build/smoke evidence is GitHub-hosted, not a local Docker run.
  Real-model CPU-container startup/latency and browser E2E remain unmeasured. Existing
  model/parity evidence stays separate. Vite warns about the552.59kB JS chunk.
- Validation: local Python607 passed/6 optional skips/2 existing dependency warnings,
  17.76s; web21 passed; Ruff/format/diff checks pass; thesis69/69 numeric assertions,
  56 sections/38 tables/6 figures,0 structural problems. Research results/protocols,
  model weights and benchmark labels unchanged; no GPU/model inference or test447 rerun.
- Updated service instructions, research-page stale FC status, README/thesis and claim
  audit with verified build scope. No production-readiness or new quality claim.
- Next stage6: build final thesis deliverables and check formatting/cross-references,
  keeping pagination provisional until a real document build. Independent transfer still
  needs its own dataset/license/protocol audit and is not supplied by build checks.


### 2026-12-05 — thesis/research plan step4: FC global-fusion error analysis completed

- Previous step3 already committed/pushed as `47c1df3`; clean tree and push up-to-date
  verified at task start. FC-E1 plan/CPU analyzer/unit tests committed as `1451efd`
  before this detailed analysis. Plan explicitly post-hoc after known FC/GFL1 outcomes.
- Added `evaluation.fc_error_analysis`: verifies raw/public summary and prediction hashes
  against frozen FC, query/group counts, all four arm means and original F3 counts/category
  means. Replayed9942 existing queries across5 jobs on CPU; no model/weights/GPU invocation,
  training, test/transfer inference, parameter selection or fresh confirmatory tests.
- Export `experiments/results/fc_error_analysis_v1.json`; plan/report
  `docs/fc_error_analysis_protocol.md`, `docs/fc_error_analysis_report.md`.
  Only aggregate slices and deterministic small ID/rank/metric examples; no benchmark text.
- Test447:128 gains/81 regressions/238 unchanged; positive contribution+.0476743,
  negative−.0288647, net+.0188096. Of97 queries with positives only below10,19 recover;
  among265 already containing top10 positives,109 gain/81 regress and3 lose all top10
  positives.85 have no judged-positive in head100 and cannot be fixed by its permutation.
  Top10 changes on444 queries, nDCG on209. Gold pool ceiling.6800 is diagnostic only.
- Historical/implicit-time mean deltas−.0213/−.0024 are descriptive, not new significant
  subgroup results or a test-selected routing rule. Gold-dependent slices/ceilings are
  prohibited as online features or test/transfer router training targets.
- Added thesis section6.15,3 tables (38 total), five test examples selected symmetrically
  by largest gains/regressions and smallest-ID head miss. Updated conclusion/defense/
  appendices and bounded causal claims in old examples. No new temporal gold labels.
- Numeric checks52→69 without removing existing assertions. CPU tests cover all-gold
  ceiling, slice contributions, recovery/harm cases, stable example selection, corrupt
  candidate coverage/pools, altered aggregates and public FC consistency.
- Validation: `.venv/bin/python -m pytest -q` —607 passed,6 optional skips,2 existing
  dependency warnings in17.21s; focused error/thesis tests21 passed. Number checker69/69;
  structure56 sections/38 tables/6 figures,0 problems; Ruff/whitespace checks pass.
  No PDF/DOCX build. Original FC results, configs, protocols and datasets unchanged.
- Next stage5: verify reproducible web/service build and CI coverage (inspect missing
  web lockfile and currently skipped web job); preserve research metrics. Independent
  external evaluation remains separate and requires dataset/license/protocol audit.


### 2026-12-05 — thesis/research plan step3: global-fusion GPU latency completed

- Step2 committed/pushed as `ad6f829`. Declared GFL1 protocol plus opt-in global-fusion
  request path committed/pushed as `c9476b6` before inference. Historical default five
  paths unchanged; global branch uses the FC z-fusion formula and head100 CE calls.
- Executed once on RTX5060Ti16GB / Ryzen7500F, Torch2.10.0+cu128, FP32/TF32off,
  thread env1, concurrency1, resident E5+CE, three warmups per method, rotating six-method
  order. Company validation495 only; no training/test447/transfer inference.
  18:28:06→18:38:43 UTC, about10m37s including setup. No failed/retried GPU attempt.
- Matched sweep p50/p95 ms: fast104.85/146.92; fullCE311.75/473.98;
  VAR155.71/213.21; family router116.30/184.79; density116.64/183.85;
  global313.00/473.88. Global nDCG10=.372598 (rounded),100 CE pairs; fast=.345107.
  These are empirical local warm-request quantiles, not HTTP/concurrent-load p95.
- Added `experiments/verify_global_latency.py`: CPU replay of all2970 saved requests,
  quality/timing/pair aggregates, coverage/candidate membership/parity, historical Git
  snapshot, frozen FC weights and raw FC prediction hash. All aggregates replay exactly.
  Live fast/VAR/global top100 match saved FC validation for all495 queries; cached
  batch64 full-candidate mismatch count remains11. No new quality hypothesis/selection.
- Aggregate-only export `experiments/results/global_latency_v1.json`; report
  `docs/global_fusion_latency_report.md`. Raw ranks/logs remain ignored under
  `artifacts/cuda_20261205/global_latency_v1/`. Setup53.15s (excludes earlier archive
  loading/config parsing); peak allocated1.941GiB, reserved2.014GiB after setup reset.
- Added separate matched thesis table (35 total), updated RU/EN abstracts, conclusion,
  appendices and defense notes. Preserve old timing observations; no mixed-sweep curve.
  Number checks42→52 without removing existing assertions; English GFL text checked too.
- Validation: `.venv/bin/python -m pytest -q` —598 passed,6 optional skips,2 existing
  dependency warnings in12.37s. Focused verifier/latency/thesis tests20 passed.
  Number checker52/52; structure55 sections/35 tables/6 figures,0 problems; Ruff and
  whitespace checks pass. No PDF/DOCX layout build. Frozen FC protocol/config/data unchanged.
- Next stage4: post-hoc gain/regression/error analysis of global fusion using existing
  FC predictions only; no test rerun, model/alpha retuning or new held-out claims.


### 2026-12-05 — thesis/research plan step2: completed FC integrated

- Step1 committed and pushed to origin/main as `aecfa5e` before this increment.
- Integrated all four FC test means, Recall@10/100, three corrected primary contrasts
  and secondary global-fusion transfer into thesis section6.6. Updated RU/EN abstracts,
  introduction, conclusion, experiment/reproduction appendices and defense speech/Q&A.
  Three new tables bring the thesis total to34; subsequent captions were renumbered.
- Kept test447's historical M4.26 exposure visible. F1/F3 confirmed against their
  respective controls; F2 inconclusive. No direct global-versus-VAR significance claim.
  FC scored full head100 for both fused arms; no selective-pair or latency gain inferred.
- Corrected `fc_fill` editorial readings after FC; frozen hypotheses, verdict rule,
  protocols/configuration and result JSONs unchanged. Prospective power cannot be
  inverted into an upper effect bound; transfer pooling does not replace the test.
- Numeric checks expanded23→42 without removing any prior assertion; added English FC
  abstract checks and a regression check for bounded positive/inconclusive readings.
- Validation: `.venv/bin/python -m pytest -q` —591 passed,6 skipped,2 existing dependency
  warnings in17.53s. Focused FC/thesis tests —18 passed. Number checker42/42; structure
  checker55 sections/34 tables/6 figures,0 problems. Ruff check/format and diff check pass.
  `fc_fill` CLI rendered a fresh review fragment from all five saved summaries.
- No training, GPU inference or test447 rerun. Document layout/PDF/DOCX build not run.
- Next stage3: measure complete-request global-fusion latency on GPU under declared
  warmup/concurrency conditions, keeping frozen FC quality results and labels untouched.


### 2026-12-05 — thesis/research plan step1: claim audit completed locally

- Added `docs/research_claims_audit.md`: evidence/claim/limit matrix and bounded contribution.
  Kept adaptive routing as the original tested question; its superiority is unestablished.
- Corrected unconditional leakage/equivalence/novelty and temporal-mechanism assertions in
  README, thesis overview/method/results/conclusion and defense notes. Dense sibling loss
  now explicitly means one epoch, not the whole final hybrid; domain-pooling assumptions
  and historical data exposure remain visible. No numeric results/protocols changed.
- Preserved numerical coverage by updating the intro text-check template to assert the
  same original dense contrast in its more precise wording; no assertion removed.
- Validation:589 tests pass/6 optional skips;15 focused thesis/meta tests pass. Ruff and
  whitespace checks pass. No model training, GPU inference or test447 rerun.
- Next stage2: integrate completed FC into thesis/defense, including careful fc_fill
  interpretation. Do not copy its unsupported best-method/power-inversion wording.


### 2026-12-05 — local CI checkout-history fix

- Python CI checkout now sets `fetch-depth: 0`: provenance tests need the historical
  preregistration commit, absent in actions/checkout's default single-commit clone.
- Reproduced the missing tree in a temporary depth1 file:// clone, fetched full local
  history and ran the exact verification module there:3 tests passed. Workflow YAML
  parsed successfully. Tests and experiment manifests remain unchanged.
- GitHub-hosted run has not yet been verified for this local workflow change.


### 2026-12-05 — local CI workflow validation fix

- Removed unsupported job-level `hashFiles()` from `jobs.web.if`. After checkout,
  a shell step checks the web lockfile and guards setup-node/cache and all npm commands
  through a step output. Missing lockfile emits an explicit skip notice.
- Parsed workflow YAML and executed the exact detection script with/without a temporary
  lockfile; both outputs and downstream guards verified. Git whitespace check passes.
  GitHub-hosted execution has not been run for this local change; actionlint unavailable.


### 2026-12-02 — FC completed, verified and exported

- Frozen source `e1f05de`; five jobs completed once, transfer3 → validation → test447.
  Inference finished16:15:21 UTC; CPU verification/export16:15:53 (19:15 Moscow).
  Total supervised wall time1h1m22s. No full-job/test retry. A preliminary validation
  smoke was interrupted by server restart and repeated in a separate directory.
- Primary test447/435groups: zero-shot hybrid0.178135, fast0.328986, family VAR0.331632,
  global fusion0.347795 nDCG@10. F1 delta+0.150851,98.33% CI[+0.123856,+0.179565];
  F2+0.002646 CI[-0.002310,+0.008529], inconclusive; F3+0.018810
  CI[+0.001894,+0.034611], confirmed. No claim of global-versus-VAR significance.
- Global fusion transfers on3/3 domains at the declared correction: deltas
  University+0.032741, ToS+0.010458, Law+0.034002. Known T1 fast/VAR outcomes
  repeated for parity. Validation remains descriptive; learned routing unestablished.
- All five means/paired intervals/category slices replayed on CPU from saved predictions.
  Frozen input/model/source/protocol hashes and public-export parity verified.
  Aggregate-only results: `experiments/results/final_cuda_v1/`; report
  `docs/final_cuda_report.md`. No benchmark texts/ranks/weights committed.
- Test447 has historical M4.26 exposure; not a pristine test. No inference job running.
- Validation before FC:589 CPU tests passed/6 optional skips;13 FC-targeted tests passed.
  No implementation changes in this result handoff. Thesis-fill draft remains ignored.


### 2026-12-01 — Thesis cross-reference check, table captions, error analysis (§6.14)

- `evaluation/thesis_xrefs.py` (+4 tests, in pytest/CI): GOST-style table captions numbered
  per chapter, figure captions, and existence of every section/chapter/appendix/table/figure
  reference. It found 30 uncaptioned tables; all now have `Таблица N.M — …` captions
  (abstract count corrected to 31 incl. the new one). 0 problems.
- `experiments/error_examples.py` → `experiments/results/error_examples_v1.json`: five
  validation queries chosen by fixed rules from committed per-query metrics (R2b gain/loss,
  VAR-CE gain/loss, first fast top-100 miss); rankings rebuilt with the Mac checkpoints
  (MPS); IDs/ranks only, no benchmark text. Thesis §6.14 paraphrases them in Russian
  (q26, q338, q1237, q971 incl. an unlabelled-but-correct passage, q41).
- Appendix B rows ERR and XREF; chapter 5.4 mentions the structure check.

### 2026-12-01 — Service parity/latency benchmark, thesis §5.8, CI, demo script

- `experiments/service_benchmark.py` → `experiments/results/service_benchmark_v1.json`
  (MPS, Mac checkpoints, real HTTP): per-query nDCG@10 identical to the research VAR-CE
  validation run for all 495 queries (fast 0.3407, VAR-CE 0.3461); fast top-50 identical to
  the R2b candidate file in 493/495 (near-tie order below rank 10). Latency p50/p95/req/s:
  fast@1 42/47/23.9, fast@4 165/175/23.9, fast+VAR-CE@1 160/318/5.8, @4 675/935/5.8
  (serialised inference; not an SLO). Ready with cached vectors: 25 s.
- Thesis: new §5.8 (service, temporal semantics, ChangeImpact, parity, latency), practical
  significance in the introduction and conclusion, updated counts (612 tests, 27 tables);
  `thesis_numbers` now checks 23 claims (all match). Appendix B row SVC.
- `.github/workflows/ci.yml` (pytest + ruff + Rust crate; web build once a lockfile exists;
  compose validation). **Not yet run on GitHub.**
- Defense: `docs/thesis/defense_demo_ru.md`, speech slide 14, deck slide «Сервис» published.
- `uv run --frozen pytest -q`: 612 passed, 5 skipped; ruff clean.

### 2026-12-01 — Demo service, stage 2: versioned knowledge base and ChangeImpact

- `temporal/validity.py` (pure interval semantics, 5 tests incl. both boundaries) and
  `service/kb/` (models, Alembic migration 0001, chunking, repository, as-of search, router).
  `service` extra now also pins sqlalchemy==2.1.9 and alembic==1.20.1 (offline relock).
- `tests/test_kb.py` (10 tests): ROADMAP M5 acceptance scenario, unknown applicability,
  validation/409/404, hybrid retrieval, migration == models and clean downgrade. Found and
  fixed a lexical-filter bug (BM25 scores <= 0 in tiny corpora).
- HTTP replay against the real `temporalproof-serve` process (BM25 only, temp DB): ready
  in 21 s; as-of search returns revision 1 for 2021-06-01 and revision 2 for 2023-01-01; the
  present-day answer becomes `review_required`; OpenAPI lists 13 paths.
- Web: "База знаний" page (documents, revision timeline with diff, as-of search, saving
  answers with citations, review flow). Still not built (no `npm install`).
- ROADMAP M5 tasks 1–4 and M6 ChangeImpact checked with the evidence above; ADR-026.
- `uv run --frozen pytest -q`: 612 passed, 5 skipped; ruff clean.

### 2026-12-01 — Demo service, stage 1 (FastAPI + React + Docker)

- `src/temporalproof/service/` (engine, loader, settings, schemas, research, api) and the
  `service` extra (fastapi==0.165.0, uvicorn==0.54.0, already in the lock; `uv lock --offline`).
  CLI: `temporalproof-serve`. 22 service tests on fakes and one on real `TokenizedBM25`.
- Real-data smoke on Mac (MPS, `artifacts/r2b/full_v3`, `artifacts/r3/full_v1`): ready in
  124 s; 2,553 non-test queries; fast + VAR-CE stages 3 / 7 / 3 / 22 / 159 ms (CE, 17 pairs).
  The smoke found and fixed a loader bug (BM25 backends need `Document`).
- `web/` React client (search page, family diff dialog, research page), `docker/api.Dockerfile`,
  `web/Dockerfile`, `web/nginx.conf`, `compose.yaml`, `.dockerignore`; `docker compose config`
  passes. ADR-025, `docs/service.md`.
- **Not run (user chose code only, no downloads):** `npm install`, `npm run build`,
  `vitest`, `docker compose build/up`. No `package-lock.json` yet.
- `uv run --frozen pytest -q`: 597 passed, 5 skipped; ruff clean.

### 2026-12-01 — FC text generator, thesis number/citation checks, Appendix B (Mac, no inference)

- `evaluation/fc_fill.py` (+5 tests): renders §6.6 table, abstract/conclusion/appendix/slide
  text from `experiments/results/final_cuda_v1/*.json`; refuses smoke runs, non-frozen
  config, a test run without 447/435 or a changed protocol hash. Verdict sentences are
  fixed in code before any FC metric (confirmed / not established / harm established).
  Documented in `docs/final_cuda_runbook_ru.md`.
- `evaluation/thesis_numbers.py` (+3 tests): 20 headline claims in chapters checked against
  committed aggregates; all 20 match. Runs inside pytest.
- `evaluation/thesis_refs.py` (+4 tests): bibliography renumbered in order of first
  citation (old→new mapping printed by `--renumber`; all 57 entry texts verified unchanged
  word for word); check runs inside pytest.
- `docs/thesis/appendix_b_reproduction.md`: module / config / summary / report per stage;
  every referenced file checked to exist (FC outputs TBD). Module-to-config mapping was
  checked against reports and config hashes, not by rerunning stages.
- `uv run --frozen pytest -q`: 575 passed, 5 skipped; `ruff check`: clean.

### 2026-12-01 — Thesis consistency pass, defense speech, literature review (Mac, no inference)

- Chapters 1–5 aligned with final findings: §4 intro and §4.6 algorithm now describe the
  fast path + VAR-CE (router kept as the tested-and-rejected variant); §5 statistics updated
  (563 tests, 68 test files, 55 reports, 84 result files) and the CUDA reproduction noted;
  introduction tasks mention VAR-CE.
- Added `docs/thesis/defense_speech_ru.md` (≈ 8-minute talk keyed to the 16 slides; FC
  slot left as a placeholder).
- Rewrote chapter 1 (review: 9 sections, related-work comparison table, chapter
  conclusions) and added 26 sources (32–57), each checked against ACL Anthology / ACM /
  dblp / arXiv / publisher pages. All 57 sources are cited in the text. New citations
  added for Bonferroni (§2.5), DerSimonian–Laird and I² (§6.12), shingling (§4.7).

### 2026-12-01 — Thesis polish, README, defense Q&A and deck (Mac, no inference)

- Rewrote the CUDA-written thesis blocks (§6.2.1 results, §6.5 results, §6.9–6.11,
  conclusion, Appendix A rows) for consistent typography and terminology. Fixed a factual
  caption error (full CE is about 3×, not 2×, slower than the fast path). Added
  `docs/thesis/00b_abbreviations.md` (GOST list of abbreviations).
- Replaced the outdated README header with a measured results summary, figures,
  reproduction steps and a repository map. The original specification is kept below a note.
- Added `docs/thesis/defense_qa_ru.md` (17 likely committee questions with data-grounded
  answers, including how to read each FC outcome).
- Built a 16-slide defense deck as a private claude.ai artifact; the FC slide keeps `[__]`
  placeholders until FC runs. 563 tests pass. Nothing is running.

### 2026-12-01 — E1 measured, thesis figures, FC power, references (Mac)

- E1 idle run: `OMP_NUM_THREADS=1 uv run --frozen python -m
  temporalproof.evaluation.rust_bm25_benchmark --output artifacts/e1/e1_v1.json` on all 2,553
  train+validation queries: 0 score-bit and 0 top300 differences; Python 57.89 ms vs Rust
  0.40 ms mean (×145; p95 ×168). Aggregate `experiments/results/e1_rust_bm25_v1.json`.
- Six thesis figures from committed aggregates via `experiments/make_thesis_figures.py`
  (validated palette, light/print). Plotted numbers in `docs/thesis/figures/figure_data.json`.
  Figures inserted in chapter 6 with captions.
- FC power (`evaluation/fc_power.py`, written after the freeze, before FC inference):
  MDE80 F1 0.036, F2 0.0079 (power 0.07 at the pooled VAR effect), F3 0.019 (power 0.97 at
  N1's +0.025). Note `docs/fc_power_note.md`; FC decisions are unchanged.
- References 23/24/27 verified against ACL Anthology, arXiv and KJDH; four uncited entries now
  cited. Novelty paragraph written within measured evidence. The docx build was not run:
  pandoc is not installed and fetching a bundled pandoc was not authorized.
  563 tests pass, Ruff clean. Nothing is running.

### 2026-12-01 — VAR meta-analysis, category slices, FC prepared (Mac, no inference)

- VAR-M (`evaluation/var_meta.py`, committed aggregates only): pooled VAR-CE over the three
  independent transfer domains +0.0022 [+0.0012,+0.0031], I² ≈ 1%, 284/148 changed queries.
  Post hoc summary; seeds summarized descriptively, not pooled. Report `docs/var_meta_report.md`.
- CAT (`evaluation/category_slices.py`): Mac validation slices; R2b significant in all six
  canonical question types, largest relative gain on multiple-versions (+127%). VAR-CE
  positive in all six, none significant alone. Report `docs/category_slices_report.md`.
  Transfer/CUDA slices need CUDA-only per-query files (runbook step 1).
- FC prepared, **not run**: `evaluation/final_cuda.py`, config
  `configs/experiments/cuda_20261201/final_cuda_fc.json`, protocol `docs/final_cuda_protocol.md`
  (supersedes the never-run Mac `final_test_protocol.md`), launcher
  `experiments/run_final_cuda.sh` (refuses dirty/unpushed trees; test last with
  `--confirm-single-use`), Russian runbook `docs/final_cuda_runbook_ru.md`. CPU smoke on a
  validation subset passed; fast/zero-shot rankings match the old final_test runner.
- Thesis: VAR-CE claim corrected for the CUDA non-replication; new §4.8, §6.12, §6.13; §6.6
  rewritten for FC; abstract, conclusion, limitations and Appendix A updated.
  561 tests pass, Ruff clean. Nothing is running.

### 2026-12-01 — N1 completed; primary routing advantage unestablished

- All9 jobs finished13:34:24–15:30:38 UTC (16:34–18:30 Moscow),1h56m14s;
  preregistered commit `8eaf2c7`. Four inner model pairs generated1650 OOF targets;
  frozen router/cost parameters preceded the final outer model's408 queries/399groups.
- All four primary utility-minus-random/density contrasts have98.75% intervals crossing
  zero. Global utility nDCG0.315455, family utility0.310315 at nominal25% budget;
  achieved call fractions23.28%/22.79%. No learned-router superiority established.
- Secondary always-global fusion0.334494 vs fast0.309379, delta+0.025115,
  unadjusted descriptive95% interval[+0.012943,+0.037365]. Always-family0.313528,
  delta+0.004149, interval[-0.000725,+0.009104]. No new winner selected on outer outcomes.
- Existing Company train has historical exposure; this is procedural isolation for N1,
  not pristine final-test evidence. Inner/outer base-fit sizes differ. All budgets and
  both deep arms retained. Cost figures model selective added deep cost, not full p95.
- Verified all9 queue-summary hashes,5 trained checkpoint pairs, original public-export
  parity and CPU replay of outer decisions/metrics/paired intervals. No raw text/ranks
  or neural weights in committed aggregate files. No new validation/test/transfer run.
- Full code validation at freeze:516 tests pass/1 optional Rust skip. Only result/docs
  changes in this handoff. No training job is running.
- Evidence: `docs/router_nested_report.md`, `experiments/results/router_nested_cuda_v1/`;
  raw ignored status: `artifacts/router_nested_cuda_v1/queue/status.json`.


### 2026-12-01 — N1 nested router training prepared

- Implemented a train-only procedural outer holdout408 queries and inner cross-fitting
  for1650 router targets. All inner neural fits exclude the outer groups. Four inner
  fits plus one outer fit each start from pinned base E5/CE, fixed3/2 epochs without
  fold-score epoch selection. Historical Company data exposure remains explicit.
- Added portable gain Ridge/log-cost Ridge and logistic controls from pre-deep features,
  plus no-explicit-temporal-feature ablation. Predictions and frozen decisions precede
  metrics; router parameters freeze before outer model inference. Global/family fusion
  and all budgets retained. Four fixed primary contrasts use group98.75% intervals.
- Durable sequential queue: `experiments/run_nested_router.py`; config and query/group
  plan: `router_nested_cuda_v1.json`, `configs/splits/router_nested_train_v1.json`.
  Status after launch: `artifacts/router_nested_cuda_v1/queue/status.json`.
- Preparation is not a measured result: neural fits/outer scores remain TBD until their
  summaries exist. No validation495, test447 or transfer rerun in this experiment.
- CPU tests cover split leakage/coverage, fit-only gold access, fixed-epoch loops with
  tiny CPU models, portable-score parity, feature whitelist, pre-CE decisions and
  predictions-before-label-access. No datasets/weights downloaded by tests.
- Validation:516 tests pass,1 optional Rust skip, existing SQLAlchemy warning.
  Ruff lint/format pass; group-plan dry-run and pinned base weights verified offline.
- Protocol: `docs/router_nested_protocol.md`; architecture boundary ADR-024.


### 2026-12-01 — train VAR error analysis and component ablation completed

- Completed accepted steps1–3: documented/export-verified prior CUDA results, analyzed
  fixed R3 VAR on training internal-dev190/184groups, and ran shared-logit CUDA ablations.
- Error analysis:17 nDCG gains/4 losses/169 unchanged,144 full-rank changes.90 queries
  have no selected mixed-judgment family and cannot change nDCG under this reordering;
  all190 have date mentions. These are exploratory observations; gold-derived slices
  are prohibited as inference-time routing features. Raw cases/text remain ignored.
- Component means: fast0.319504, globalCE0.219804, familyCE0.321265,
  family fused0.329777, global fused0.353719, shuffled family fused0.307562.
  Family constraint delta+0.101461,98.3333% CI[+0.050765,+0.154391]; real-minus-shuffle
  +0.022215 CI[+0.011988,+0.034056]. Fusion-minus-familyCE interval crosses zero.
  These are reused train-dev contrasts, not fresh generalization evidence.
- Global fusion is a secondary training hypothesis; no new policy/checkpoint/alpha
  adopted or inferred on already observed validation/transfer/test. No larger router fit.
- All190 independent cached family ranks and original full-CE metrics reproduce exactly;
  fast-only preserves ranks. CPU replay verified all component ranks/means/primary CIs;
  secondary Recall@10 and unchanged candidate Recall@100/300 exported separately.
- Validation:500 CPU tests pass with reviewed reference checks;1 optional Rust skip,
  existing SQLAlchemy warning. Ruff lint/format pass. GPU run and CPU evidence replay done.
- Evidence: `docs/var_train_error_report.md`, `docs/var_component_ablation_report.md`,
  config/protocol `var_components_cuda_v1.json`/`docs/var_components_protocol.md`;
  aggregate-only `experiments/results/var_components_cuda_v1/`. No task job running.


### 2026-12-01 — CUDA follow-up completed and verified

- All11 jobs finished08:25–11:09 UTC,2h44m34s; preregistration `b6529c7`.
  Git-tree source/config/protocol/input hashes, all trained epoch weights and
  R2b→R3→VAR dependencies verified by `experiments/verify_cuda_followup.py`.
- T1: all9000 queries/3 separate30000-passage corpora. FT hybrid vs zero-shot positive
  at corrected98.3333% on3/3 domains. Fixed VAR positive on University/Law, ToS inconclusive.
  Learned family router beats neither random nor matched-call density conclusively.
- Procedure seeds1729/1730/1731: VAR point deltas positive in all, only1731 conditional95%
  interval above zero. No best-seed replacement; changes include internal-dev/mining.
- Full warm CUDA request val495, concurrency1: fast p50/p95 92.05/127.29ms,
  VAR143.66/191.72ms, learned105.07/168.09ms, density103.77/167.84ms.
  Batch1 vs cached64 differs on11 rankings; metrics computed on saved live predictions.
- No new test447 inference. All results, including negative/inconclusive findings,
  exported without raw text/weights under `experiments/results/cuda_followup_20261201/`.
- Reports: `docs/cuda_followup_{transfer,seed,latency}_report.md`; thesis §6.9 updated.
  Next authorized increment: train-only VAR error analysis and component ablations;
  broader cross-fitted router training is a later task.


### 2026-12-01 — frozen CUDA VAR replication and prepared ordered follow-up

- Completed original R3-based alpha0.25 VAR on Company validation495: nDCG0.3456712887
  versus fast0.3451068883, delta+0.0005644004, group95% CI[-0.0041194357,+0.0051936924].
  Mac positive validation advantage is not confirmed; no alpha/VCE reselection.
- Completed CUDA R4 feature reconstruction, all685 fast rankings match saved R2b.
- Fitted family-CE logistic only on Company train internal-dev190 (17 gains), froze
  all policies/quantile thresholds before any new transfer inference. Reused dev is
  selection-biased. Validation learned0.3461812, density matched-calls0.3469702; learned
  superiority is not established.
- Code/config/protocol prepared for ordered T1 University/ToS/Law → cached router
  analysis → procedure seeds1730/1731 → idle complete GPU request latency. The queue
  requires clean pushed HEAD and frozen input digests before inference, saves durable
  per-job status, stops on failure/source drift and never runs two GPU jobs concurrently.
- Preparation is not completion: consult
  `artifacts/cuda_20261201/followup_queue_v1/status.json` for execution state. Transfer,
  seed robustness and full-request results are TBD until their summaries exist.
- Validation:488 CPU tests pass with reviewed reference checks;1 optional Rust skip.
  Ruff lint/format pass; queue dry-plan and real frozen-dependency hashes validated.
- New F1/test447 remains excluded; historical M4.26 exposure is explicit.
- Evidence: `docs/var_ce_cuda_validation_report.md`, `docs/combined_cuda_protocol.md`,
  `experiments/results/cuda_followup_20261201/`; raw runs/weights stay ignored.


Last verified: **2026-12-01**. Only executed work is recorded below. Earlier milestone entries describe their historical state; M4.26 has now evaluated final test.

## Current state

- **VCE-A1 matched-support negative ablation:**4 sequential CUDA trainings,
  identical1318 positives/717 fit queries, width4 and83 steps each. Evaluated
  190 internal-dev queries/184 groups. Date-only minus real-sibling VAR-alpha0.25
  delta−0.004675,98.3333% interval[−0.010762,−0.000187]. Duration/mixed
  primary intervals include zero. All new arms trail frozen R3 in point mean;
  none adopted.20000-draw post-hoc sensitivity preserves decisions. All four
  weights/budgets/IDs verified;477 tests pass/1 Rust skip. See [report](../vce_negative_ablation_report.md).

- **VCE-D1 paired GPU diagnosis:**190 internal-dev training queries/184 groups;
  original means reproduced exactly. VCE-minus-R3 VAR-alpha0.25 delta−0.010507,
  interval[−0.017958,−0.003518]. Pool gain+0.011248 interval crosses zero.
  7 retrieval gains/17 regressions/166 unchanged; source-record mixture does
  not fully explain the loss. No fit or held-out inference.471 tests pass,
  1 optional Rust skip; see [diagnostic](../vce_diagnostic_report.md).

- **2026-12-01 CUDA queue completed:** pulled34 commits to42e2fba; reproduced
  missing Mac R2b/R3 as new CUDA checkpoints and finished VCE plus A0–A4 and
  comparison,9/9 successful jobs,1h43m24s. R2b selected epoch3: hybrid validation
  nDCG0.345107 vs zero-shot0.192729, delta interval[+0.131010,+0.175212].
  R3 selected epoch2: CE0.214872 vs fast0.345107, harmful. VCE pool dev improves
  0.772859→0.784107 but VAR-alpha0.25 falls0.329777→0.319270; no VCE adoption.
  A1/A3 primary dense ablations are harmful at98.75%; A2/A4 are inconclusive.
  All epoch/checkpoint/dependency hashes verified; A0 matches full CUDA epoch1.
  469 tests pass/1 optional Rust skip; Ruff passes. At this initial-queue checkpoint
  T1/F1/E1 had not run; the later T1/seed/GPU follow-up above is now completed.
  See [execution/results](../cuda_pending_runs_20261201.md).

- **M0:** reproducible Company Policies data audit, strict typed JSONL adapter, synthetic
  CPU fixture and metric/schema/audit tests implemented and run.
- **M1:** frozen grouped split and independent CPU BM25 implemented; 81 CPU tests pass.
  Two runs on the same 100 validation queries / full 30,000-passage corpus have identical
  rankings, qrels and quality metrics. nDCG@10 0.175959, Recall@10 0.230000, Recall@100
  0.393333. These are development-subset measurements; a BM25-only final-test run is not evaluated.
- **Local tracking:** optional MLflow 3.18.0 SQLite/artifact store, loopback UI, idempotent
  historical import and `--mlflow` are implemented. M1 validation100, a separate train
  integration smoke, M2/M3, M4 pilots, grouped-router OOF, frozen validation495 and
  native TimelyRAG comparisons and the train-only date-role audit are FINISHED locally. The final M2
  records are tagged `environment_lock_verified`; M4.26 final-test tracking is now FINISHED too.
- **M2:** pinned multilingual E5 GPU encoder, FAISS cosine index/cache, RRF fusion and
  insertion-time diagnostic implemented. On the original validation100, nDCG@10 is
  BM25 0.175959 / dense 0.150042 / hybrid 0.207685 / hybrid+insertion 0.203661.
  Paired intervals contain zero; no superiority claim.
- **M3:** fixed compact MiniLM cross-encoder, checked frozen hybrid candidates, complete
  pair-score output and GPU/CPU-stage profiling implemented. Two runs have byte-identical
  rankings/scores, qrels/configs and metrics. nDCG@10 **0.109982**, below hybrid 0.207685;
  7 query gains / 33 regressions, mean incremental rerank **149.703 ms**, p95 204.211 ms.
  Recall@100 stays 0.415 per unchanged candidates. Negative result retained locally.
- **M3 Korean follow-up:** pinned bge-reranker-v2-m3-ko reaches nDCG@10 **0.163721**,
  above MiniLM but below hybrid; 11 gains/28 regressions versus hybrid, mean incremental
  rerank **1,148.100 ms**, p95 **1,500.089 ms**. Two GPU runs have identical scores and
  metrics; source/candidate/qrel integrity verified. **124 CPU tests pass**. No default
  model switch, router training, further model sweep or test evaluation.
- **M4 initial pilot:** 100 train queries / 100 source groups, strict pre-deep features
  checkpointed before reranking, separate train-only gain/cost targets. Hybrid nDCG@10
  **0.181688**, deep **0.158216**, fixed disagreement rule **0.187237** (64% routed).
  Deep gains/regressions/unchanged **15/18/67**; 45 pools have no gold. Rule delta's
  interval includes zero and modeled cost is high. Both GPU stages/targets/features
  replay exactly; **140 CPU tests pass**. No fitted router or held-out evaluation.
- **M4 learned router:** a fresh GPU train500 collection (493 source groups) and five-
  fold grouped OOF balanced logistic models are implemented. Primary full/penalty-0/10%
  cap routes **49/500**, nDCG@10 **0.198929** versus fast **0.197016** and matched agreement
  **0.204155**. Primary intervals include zero; no learned advantage established. Full/
  no-explicit-temporal variants and all three penalties retained. Final primary JSON
  model is fitted on the selected 500 train rows for later validation. Exact model/OOF
  replay, strict source/group/feature guards and **157 CPU tests** verified.
- **M4 frozen development validation:** all **495 validation queries / 462 groups**, same
  full corpus/candidate/model protocol. Unchanged train500 primary routes **49/495**,
  nDCG@10 **0.190746** versus hybrid **0.198972**, agreement **0.198817**, random **0.194573**,
  all-deep **0.148561**. Primary delta −0.008226, paired group interval
  **[−0.016980, −0.000566]**; matched-control intervals include zero. Negative primary result
  retained. No validation refit/targets/threshold tuning; no test evaluation. Exact CPU
  decision/metric/interval replay and original validation100 GPU scores/ranks/qrels verified;
  **167 CPU tests**, Ruff and local MLflow pass. This set includes prior model-selection
  validation100; it is not an independent final test. See the [report](../m4_router_validation_report.md).
- **M4.2 failure audit / conservative rank blending:** cached train500/validation495
  diagnoses no/some/all gold in pool **211/147/142** and **211/152/132**. Rank interpolation
  weights 0/.05/.10/.20/.30 selected only within training groups; final **.20** frozen before
  loading validation. Fold-selected OOF nDCG **0.196354** vs fast 0.197016 (interval includes
  zero); frozen validation blend **0.196351** vs fast 0.198972. Old 49 logistic routes with
  blend reach **0.199371**, delta **+0.000399** interval **[−0.001881, 0.002920]**, secondary
  transfer only, not a new trained router. All source/checkpoint/official-qrel checks and
  exact whole-experiment CPU replay verified; **188 CPU tests**, Ruff and local MLflow pass.
  No new neural inference, router fit/targets, validation grid search or final test.
  See [report](../m4_rankblend_report.md). Hybrid remains the reference.
- **M4.3 native TimelyRAG auto code:** pinned original helpers + qrel-free adapter;
  all495 validation queries/462 groups, full30k corpus. Native BM25 nDCG **0.154621 →
  0.146812**, E5 **0.141065 → 0.131546**, hybrid **0.198335 → 0.173203**. BM25/E5
  intervals include zero; hybrid delta **−0.025133**, interval **[−0.037790,−0.012204]**.
  Full-qrel and reference-prefix metrics stay separate. BM25 is a matched local code
  reproduction; E5/hybrid are transfers, not BGE-M3/published whole-benchmark results.
  E5 ran on CUDA; corpus cache reused, no model download. Two GPU runs have identical
  scores/ranks/qrels/alpha/quality. Exact original-auto top10 parity on1485 real pairs,
  CPU replay and206 tests with integration enabled; default202 pass/4 optional skips.
  Seven final MLflow runs FINISHED. No benchmark oracle, fit/targets or test evaluation.
  See [report](../m4_timelyrag_reference_report.md).
- **M4.4 train date-role audit:** all2,058 train queries/1,994 groups; fixed40-group
  raw/derived inspection. Source QET matches employment-cued mentions in1,478 queries,
  heuristic coverage only, not gold/error rate. New text-only conservative policy selects
  267 precise anchors (106 as-of/161 policy), otherwise fast bypass1,791. Train500 cached
  top100 has50,000 candidate occurrences,25 unknown insertions,12,672 later/equal, no
  explicit document event metadata; no filtering/relabeling. Two audits have byte-identical
  seven files/manifest. Frozen prospective QET-only ablation; no retrieval quality measured,
  neural inference, new router fit or validation/test role analysis. 242 tests with
  source integration; default238 pass/4 skips. Local metadata-only MLflow FINISHED.
  See [audit report](../m4_query_time_audit_report.md).
- **M4.5 frozen QET-only train500:** fixed hybrid top100 pools,493 groups. Fast nDCG
  0.1970158265, native auto0.1641136016, role-QET + bypass0.1944454822. Primary delta
  −0.0025703443, group95% interval[−0.0075911697,0.0010854833],8/9/483; train gate fails.
  Native auto with same bypass0.1929177586: QET-only delta+0.0015277235 interval crosses
  zero. Only63 temporal CPU calls/55 changed points;437 exact fast bypasses. All pools/
  Recall100 unchanged;211 queries/25 active queries lack positives in pool.20 stable files
  replay exactly,500 native +63 override top10s match original auto before metric/oracle.
  262 source-enabled tests; default257 pass/5 skips. No new validation/test, model fit,
  neural inference or adoption. Metadata-only local MLflow FINISHED. See
  [report](../m4_qet_ablation_report.md).
- **Environment:** `pyproject.toml`, `uv.lock`, Python >=3.11 declared; validation executed
  on Linux x86-64, CPython 3.13.11. Actual locked versions include Pydantic 2.14.4,
  pytest 9.2.0, Ruff 0.16.10, rank-bm25 0.2.2, NumPy 2.5.5 and sklearn 1.9.1 (routing extra).
  Second workstation verified 2026-11-30: macOS 26.5.1 arm64, uv-selected CPython 3.12.13,
  same lock with all extras (torch 2.10.0 MPS available, no CUDA; faiss-cpu 1.16.0).
  CPU BM25 validation100 `run.trec`/`qrels.tsv` are byte-identical to the Linux run.
  GPU (CUDA) experiments have not been replayed on this machine.
- **Research results:** M1–M3 validation-subset baselines, M4 train utility targets and
  grouped-OOF routing/control, blending, native auto-code validation and the frozen
  M4.26 test447 comparison. Its primary interval includes zero. No live routed-service
  load test or official whole-benchmark reproduction.
- **Application:** no API, database, UI, generation or ChangeImpact implementation.
- **Data:** pinned 5.8 MB archive in ignored `data/raw/`; derived reports in ignored
  `artifacts/`. No source benchmark content is committed; test data is independently authored.
- **M4.6 document rule-start audit:** 5,515 of 18,682 distinct training passages have
  a selected explicit start day. 1,029 selected days differ from insertion and 11
  have unknown insertion. Inspected 40 deterministic passages. The extractor is
  frozen and abstains on recognized ranges, qualifications and competing starts.
  Byte-identical CPU replay and 282 integration-enabled tests passed. Retrieval
  metrics are pending. See [report](../m4_document_time_audit_report.md).
- **M4.7 exact policy-start comparison:** 37 eligible train500 queries, 33 with
  a top100 match and 25 adjacent swaps. Full-qrel nDCG@10 0.197092 vs hybrid
  0.197016 and insertion-day control 0.197648. Paired gain vs hybrid +0.000076
  with interval [−0.001052, +0.001424]. Train gate failed. 284 tests and exact
  replay passed. See [report](../m4_exact_start_report.md).
- **M4.8 candidate depth:** expanding both RRF inputs from 100 to 300 at
  output top100 recovers positives on 14 of 211 previously empty queries and
  loses all positives on 7 others. Recall@100 0.426433→0.434400, paired interval
  [−0.002946, +0.019239] for the change. Train gate failed. GPU query encoding
  with cached corpus embeddings. See [report](../m4_candidate_depth_report.md).
- **M4.9 character lexical replacement:** fixed NFKC/casefold/whitespace-removed
  trigrams with BM25 and E5, top100 per arm. Recall100 0.426433→0.429767,
  interval for delta [−0.014240, +0.019933]. nDCG10 0.197016→0.191396.
  Rescued 16 originally empty queries and lost all positives on 18 others.
  Training gate failed. See [report](../m4_character_retrieval_report.md).
- **M4.10 protected-prefix candidate union:** hybrid first50 plus unique
  character candidates to top100. Recall100 0.426433→0.436100, paired interval
  for delta [−0.004319, +0.024068]. Rescued14 and lost-all12. Protected prefix
  metrics remain equal by construction. Train gate failed. Exact four-file
  replay, 290 tests and local metadata logging passed. See
  [report](../m4_candidate_union_report.md).
- **M4.11 pair audit:** 1,248 published positives for train500 and507 inside
  candidate pools. Found74 unjudged positive-text aliases across50 queries,
  including23 in naive top-four sampling. Cleaned sampling retains2,000 weak
  pairs. Five grouped partitions frozen for training feasibility.
- **M4.12 lexical logistic reranker:** grouped OOF nDCG10 0.006309 vs hybrid
  0.197016. RRF score coefficient is negative in every fold, consistent with
  top-ranked negative sampling bias. Failed gate. Exact model/metric replay,
  293 source-enabled tests and metadata-only MLflow verified. See
  [report](../m4_pair_training_report.md).
- **M4.13 rank-stratified weak examples:** changed only negative sampling
  to one hash-selected unique example per rank quartile. OOF nDCG10
  0.196417 vs old-sampler0.006309 and hybrid0.197016. Paired delta vs hybrid
  −0.000599, interval[−0.004695,+0.003286]. Gate failed. All five RRF
  coefficients changed sign. Two full replays and old-control metric parity
  verified.295 tests passed. See [report](../m4_stratified_pair_report.md).
- **M4.14 pair-feature ablation:** text-only OOF nDCG10 0.141391,
  retrieval-only0.197016, all-features0.196417. Text-minus-full interval
  [−0.072652,−0.037634]. Both retrieval coefficients positive in every
  fold, preserving baseline order. Full control reproduces M4.13 metrics.
  Two ablation replays,297 tests and local MLflow verified.
  See [report](../m4_pair_feature_ablation_report.md).
- **M4.15 temporal pair features:** added comparable-policy-day indicator
  and exact-day match to the full stratified learner. OOF nDCG10 0.199088
  vs non-temporal0.196417 and hybrid0.197016. Incremental delta+0.002671,
  interval[+0.000339,+0.005338]. Primary interval versus hybrid crosses zero.
  Coverage596 comparable pairs/187 matches on37 queries. Two model/metric
  replays, matched control parity and299 tests passed. See
  [report](../m4_temporal_pair_report.md).
- **M4.16 temporal permutation:** joint availability/match shuffle within
  each query preserves596 known pairs/187 matches on37 queries. Actual
  nDCG10 0.199088 vs shuffled0.196015 and non-temporal0.196417.
  Actual-minus-shuffled interval[+0.000011,+0.006411] is borderline and
  conditional on one fixed permutation. Two complete replays, original
  temporal-control parity and301 tests passed. See
  [report](../m4_temporal_shuffle_report.md).
- **M4.17 match-only permutations:** preserve passage availability and shuffle
  equality only among known-date rows. Three fixed seeds give OOF nDCG10
  0.197018–0.197723 vs actual0.199088. Two actual-minus-control intervals
  positive and one crossing zero. Actual-minus-mean-control+0.001833,
  interval[+0.000482,+0.003369]. Three exact replays and303 tests passed.
  See [report](../m4_match_shuffle_report.md).
- **M4.18 availability-only ablation:** OOF nDCG10 0.198127 vs full
  temporal0.199088 and non-temporal0.196417. Availability-minus-none
  interval[−0.000190,+0.003905]; full-minus-availability
  interval[−0.000553,+0.002552]. Primary hybrid interval crosses zero.
  Two complete replays, full-control parity and305 tests passed.
  See [report](../m4_availability_ablation_report.md).
- **M4.19 document-scope sensitivity:** frozen parser applied to all30,000
  shared corpus IDs. Comparable pairs596→957 and matches187→288 on37 queries.
  OOF nDCG10 0.198011 vs restricted0.199088. Scope delta−0.001078,
  interval[−0.002414,−0.000082]. Primary hybrid interval includes zero.
  Coverage frozen before fitting, five-file replay and307 tests verified.
  See [report](../m4_document_scope_report.md).
- **M4.20 frozen confirmation:** fit two models on original train500,
  evaluate1458 queries/1441 other training groups after excluding recorded
  inspection groups. Temporal nDCG10 0.190504 vs hybrid0.187935 and
  non-temporal0.188990. Primary delta+0.002569 interval[+0.000714,+0.004544].
  Incremental delta+0.001515 interval[+0.000415,+0.002660]. Positive local
  confirmation. Five-file GPU replay, pre-outcome plan parity and309 tests
  passed. See [report](../m4_confirmation_report.md).
- **M4.21 frozen validation495:** exact M4.20 models, original hybrid
  pools and full-corpus date policy. Temporal nDCG10 0.196970 vs
  hybrid0.198972 and non-temporal0.196142. Primary delta−0.002002,
  interval[−0.005049,+0.001034]. Recall10 falls with a negative interval.
  Gains/regressions/same22/33/440. Four-file replay and314 tests passed.
  See [report](../m4_frozen_pair_validation_report.md).
- **M4.22 fixed explicit-date gate:** retrospective training analysis
  motivated by validation failures. Routes37/500 OOF and118/1458 remaining
  queries. OOF nDCG0.197779 vs hybrid0.197016, interval crosses zero.
  Remaining frozen nDCG0.189512 vs hybrid0.187935, delta interval
  [+0.000498,+0.002773]. Route counts concern cheap linear scoring,
  with runtime savings unmeasured. Five-file replay and316 tests passed.
  See [report](../m4_date_gate_report.md).
- **M4.23 fixed gate validation495:** exact frozen rule/models; routes41/495.
  nDCG0.200023 vs hybrid0.198972; delta+0.001051, interval
  [−0.000672,+0.003185]. Recall10 slightly lower; no established hybrid gain.
  CPU callback mean0.146ms vs always0.879ms, excludes retrieval/cache build.
  Validation-motivated development provenance retained. Four-file replay,
  319 tests and Ruff checks passed. See [report](../m4_date_gate_validation_report.md).
- **M4.24 training-group robustness:** unchanged gate, separate train500 OOF
  and remaining1458 frozen cohorts. Remaining-train nDCG deltas positive in
  all5 fixed hash buckets; removing top5 gain groups leaves+0.000762.
  Train500 removing top3 groups yields−0.000829. Matched random-query-budget
  control and group weighting reported as retrospective diagnostics.
  Three-file final-source replay,327 tests and Ruff passed.
  See [report](../m4_gate_robustness_report.md).
- **M4.25 frozen protocol/live GPU smoke:** comparison JSON+SHA freeze ranking,
  gate, metrics and timing.100 known train groups,9 routes. Gated nDCG0.159394
  vs hybrid0.162288; delta−0.002894 interval[−0.007954,+0.000670].
  Full-request mean ms: hybrid91.339/always92.419/gated91.923; replay
  91.938/92.488/91.836. Separate postprocessing savings are small in total.
  Four-file replay,333 tests and Ruff passed. Test was unevaluated at M4.25.
  See [report](../m4_live_gate_report.md) and [protocol](../m4_final_comparison_protocol.md).
- **M4.26 frozen final test447/435 groups:** unchanged M4.25 protocol and
  M4.20 weights. Routes42/447; gated nDCG0.188200 vs hybrid0.186293,
  delta+0.001907 interval[−0.000850,+0.005218]. Primary success not met.
  Always0.190150 also has a hybrid interval crossing zero. Gains/losses/same
  9/5/433. Full-request mean ms hybrid95.544/always96.581/gated95.791;
  replay92.733/93.788/93.141. Four-file replay,338 tests and Ruff passed.
  Test outcomes now observed; no post-test tuning. See [report](../m4_final_gate_test_report.md).
- **M4.27 TEMPO Iota audit/transfer smoke:** pinned public data/code, declared
  CC-BY-4.0 data license; code license absent.10 main queries/10372 documents,
  10 step parents/32 nested steps; no native time fields. Full-corpus nDCG
  BM250.163208/dense0.293726/hybrid0.342427/always0.330918/gated0.342427.
  Frozen Korean policy-day extractor has zero query/document coverage:0 routes.
  Offline benchmark-mask BM25 Recall1000.406667 vs full0.373333; no judge calls
  or official reproduction. Four-file GPU/cache replay,346 tests and Ruff passed.
  See [card](../tempo_data_card.md) and [report](../m4_tempo_iota_report.md).
- **M4.28 English-cue development diagnostic:** Iota lexical/calendar cues10/10,
  complete calendar day1/10, yearless day1/10, policy-context/day0/10.
  Documents:569 complete-day/40 policy-context records out of10372; these are
  mentions/co-occurrences, not validity. Cached top100 has dated documents for
  all10 queries. New extractor selects no target and changes no ranking/route.
  Law reserved unopened. Four-file replay,357 tests and Ruff passed.
  See [report](../m4_english_time_audit_report.md).
- **R1 error decomposition (development only):** CPU BM25 on train2058/validation495.
  978/2058 train queries have no positive in top100; only 12.3% of nonrelevant top10
  passages are record-local siblings. Text-identity ceiling nDCG@10 0.979. Oracle-pool
  version selection: BM25 0.712, date overlap 0.726 (+0.0147 [+0.0103,+0.0195]),
  insertion recency 0.693 (negative interval), ceiling 0.979. First-stage recall is the
  dominant loss; version selection a second gap. Test refused in code; 366 tests pass, 5 optional skips.
  See [report](../r1_error_decomposition_report.md).
- **R2a Korean morphology BM25 (development only):** Kiwi content morphemes with
  number+unit tokens, untuned BM25. Train Recall@100 0.3736→0.3917, delta +0.0181
  [+0.0034,+0.0323]; nDCG@10 +0.0052 (interval includes zero); validation nDCG +0.0128
  (interval includes zero). Recall@300 stays <0.49. Adopted as development lexical arm.
  kiwipiepy 0.25.1 added as `korean` extra. See [report](../r2a_korean_bm25_report.md).
- **R2b E5 fine-tuning (development, validation scored once):** pre-registered train-only
  contrastive fine-tuning, epoch 3 selected on internal dev (0.1332→0.3205). Validation
  fine-tuned hybrid nDCG@10 **0.3407** vs zero-shot hybrid 0.1927, primary Δ **+0.1479
  [+0.1271,+0.1699]**; Recall@100 0.4394→0.6519; queries without a positive in top100
  87/495 (Kiwi 208). One seed; transfer to unseen domains pending.
  See [report](../r2b_e5_finetune_report.md).
- **R3 cross-encoder fine-tuning (development, validation scored once):** epoch 2 selected
  (internal dev 0.2228 vs fast 0.3174). Validation rerank nDCG@10 0.2052 vs fast 0.3407,
  primary Δ −0.1355 [−0.1636,−0.1089]; vs zero-shot +0.0931. Record-pool version
  selection 0.7882 (zero-shot 0.7305; R1 BM25 0.707), success@1 0.642. Mean deep latency
  1,451 ms on M3 MPS. See [report](../r3_cross_encoder_report.md).
- **R4 adaptive router (development, validation scored once):** primary router b=0.25 vs
  matched random +0.0038 [−0.0110,+0.0195]; every policy below fast because full rerank is
  worse; oracle 0.3885. High near-duplicate density routing is significantly worse than random.
  Strict parity 685/685. See [report](../r4_router_report.md).
- **VAR-CE (new method, development + one validation run):** frozen R3 CE applied only
  inside near-duplicate families touching the top10 (τ 0.5), within-family fusion α 0.25
  selected on internal dev. Validation nDCG@10 **0.3461 vs 0.3407**, Δ **+0.0055
  [+0.0011,+0.0099]**, 34/21/440, 17.1 CE pairs per query. See [report](../var_ce_report.md).
- **T0 transfer audit / T1 frozen protocol:** University, Terms of Service and Law
  (3,000 queries / 30,000 passages each) share the Company schema. Law needs a documented
  drop of 10 `doc_id` fields. Overlap with Company is nil (0/1/0 exact passages, no sampled
  near-duplicate ≥0.5). T1 freezes the R2b/R3/R4 artifacts and three Bonferroni-adjusted
  families (P1 dense fine-tuning, P2 deep rerank, P3 router) before any transfer-domain
  model run. See [data card](../transfer_data_card.md) and
  [protocol](../t1_transfer_protocol.md).
- **E1 Rust BM25 (engineering):** PyO3 extension `rust/bm25` (optional `rust` extra)
  reproduces `rank_bm25.BM25Okapi` bit for bit. 25 random corpora and a Company smoke run
  (100 queries, 30k passages) show 0 score-bit and 0 top300 differences. Idle-machine
  latency is pending; a loaded smoke run measured 338 ms Python vs 1.9 ms Rust.
  See [report](../e1_rust_bm25_report.md).
- **Pending runs:** see [PENDING_RUNS.md](PENDING_RUNS.md) (nothing is running).
- **Next increment (user-prioritized research track, Mac/MPS only):** strengthen the
  first stage on train only — an in-domain fine-tuned compact bi-encoder (pinned E5-small
  downloaded and verified on the Mac) with mined hard negatives — then a sibling-aware fine-tuned
  cross-encoder and a revived router. TEMPO Law coverage checks are deferred.

## Verified work log

### 2026-11-30 — Night queue stopped; pending runs documented

- At the user's request every queued job was stopped at 23:38. Nothing is running.
  A0 (ablation control) completed before the stop: internal-dev epoch 1 0.2969, identical
  to R2b full_v3 epoch 1. A1–A4, the ablation comparison, E1, the version-CE training and
  the paused T1/final test are listed with commands in `docs/agent/PENDING_RUNS.md`.

### 2026-11-30 — Version CE with date counterfactuals (code only; training deferred)

- Added `training/counterfactual.py`, `training/version_groups.py`,
  `evaluation/version_ce.py`, `configs/experiments/version_ce_v1.json` and 8 tests
  (483 tests pass). Fit pools yield 4,263 version groups (2.3 real siblings + 4.7
  counterfactuals on average; 20,040 synthetic texts).
- CPU smoke (`--smoke --device cpu`, 3 steps, 10 dev queries) completed end to end. Full
  training (about 267 steps, about 55 min on MPS) is deferred to the morning at the user's
  request.
- The A0 ablation control reproduced the R2b full_v3 epoch-1 loss at step 140 exactly (1.7916).

### 2026-11-30 — R4 full run and VAR-CE validation

- The night chain ran R4 (`artifacts/r4/full_v1`); the summary is committed as
  `experiments/results/r4_router_v1.json`.
- `uv run --frozen python -m temporalproof.evaluation.var_ce --config
  configs/experiments/var_ce_v2_frozen.json --partition validation --output-dir
  artifacts/var_ce/validation_v2` (single run, config committed beforehand); the summary is
  committed as `experiments/results/var_ce_validation_v2.json`.

### 2026-11-30 — VAR-CE fusion selected on internal dev; frozen for validation

- `var_ce_v2.json` (alpha grid committed in `1f7653c` before scoring) on internal dev:
  alpha 0.25 nDCG@10 0.3265, Δ +0.0091 [+0.0027,+0.0165], 18/3/169 (selected by the
  pre-declared rule); 0.5: +0.0068; 0.75: +0.0086; 1.0: +0.0063. Best-of-4 selection makes
  the dev interval optimistic. Frozen config `var_ce_v2_frozen.json` (alpha 0.25) committed
  before its single validation run.

### 2026-11-30 — VAR-CE on internal dev

- `uv run --frozen python -m temporalproof.evaluation.var_ce --config
  configs/experiments/var_ce_v1.json --partition internal_dev --output-dir artifacts/var_ce/dev_v1`
  (config committed in `a047b01` before scoring): nDCG@10 0.3237 vs fast 0.3174,
  Δ +0.0063 [−0.0115, +0.0239], 30/24/136; R3 full rerank on the same set was 0.2228.
  17.3 CE pairs per query instead of 100, 1.13 s/query on CPU. Development check only.

### 2026-11-30 — V3 version-family diagnostics (code; full run in progress)

- Added `retrieval/version_families.py` (label-free near-duplicate families, slot-preserving
  within-family reordering, oracle and as-of keys), `evaluation/v3_family_diagnostics.py`
  and 6 tests. Diagnostics use train fit queries with Kiwi top100 only.
- A 50-query smoke run showed: family purity 0.93 at τ=0.5, an oracle within-family
  headroom of +0.034, an as-of rule near zero, and strict document start dates on only
  26% of candidates. These are smoke numbers; the full fit run is in progress.

### 2026-11-30 — Pause of T1 and final test; VAR plan

- At the user's decision, T1 and the final test were removed from the night queue
  before either started. No transfer or test447 outcome exists for pipeline v1. Both
  protocols stay frozen. A combined pre-registration with the new VAR method will precede
  them. The night queue is now `artifacts/chain_night_v2.sh`: R3 → R4 → R2b-A
  ablations → comparison → E1.
- Plan: `docs/var_plan.md` (V0 date normalization, V1 CE–fast fusion, V2
  date-counterfactual negatives, V3 version families + as-of selector, V4 seeds).

### 2026-11-30 — Final-test protocol and runner (test not run)

- Added `docs/final_test_protocol.md`, `configs/experiments/f1_final_test.json`,
  `evaluation/final_test.py` and 3 tests (459 tests pass). `evaluate_domain` in T1 gained
  optional `query_ids`/`groups` arguments. Defaults keep T1 behaviour, and the T1 tests
  pass unchanged.
- The smoke run (`--smoke`, 20 validation queries, smoke inputs, CPU) completed end to end
  without reading the test partition. Test447 has not been evaluated by the new pipeline.

### 2026-11-30 — R2b-A ablation design (pre-registered, queued)

- Added `stop_after_epoch` and `alias_protection` to `FinetuneConfig`. Defaults reproduce
  R2b exactly and the committed R2b config loads unchanged. Added
  `evaluation/r2b_ablation.py`, five configs `configs/experiments/r2b_ablation_*.json` and
  tests (456 tests pass).
- Protocol `docs/r2b_ablation_protocol.md`: epoch-1 control versus no siblings, no lexical
  negatives, in-batch only and no alias protection; primary metric is validation dense
  nDCG@10 with Bonferroni (4) intervals. The runs are queued on MPS after T1; no ablation
  result exists yet.

### 2026-11-30 — Thesis draft and T1 smoke

- Started the Russian thesis draft in `docs/thesis/` (introduction, review, data and
  methodology, diagnosis, method, partial results, bibliography). Unmeasured stages are
  marked TBD. Bibliography items marked [проверить] still need source verification.
- T1 CPU smoke on smoke inputs: `uv run --frozen python -m temporalproof.evaluation.transfer_t1
  --config configs/experiments/t1_transfer.json --output-dir artifacts/t1/smoke_cpu_v1 --smoke
  --device cpu --smoke-r2b artifacts/r2b/smoke_v1 --smoke-r3 artifacts/r3/smoke_cpu_v3
  --smoke-r4 artifacts/r4/smoke_cpu_v3` completed end to end (University, 60 records).
  Numbers are not results.

### 2026-11-30 — E1 / Rust BM25 parity

- `cargo test --release`, `cargo clippy --release --features python -- -D warnings` and
  `cargo fmt --check` pass in `rust/bm25`. `uv lock` added only the local
  `temporalproof-bm25` package, and `uv sync --frozen --all-extras` built it with maturin.
- `OMP_NUM_THREADS=1 uv run --frozen python -m temporalproof.evaluation.rust_bm25_benchmark
  --output artifacts/e1/smoke_v1.json --query-limit 100`: 0 parity differences.

### 2026-11-30 — T1 transfer runner (not yet smoke-tested)

- Added `evaluation/transfer_t1.py` and 7 CPU tests (420 tests pass in total). It verifies the
  frozen R2b/R3/R4 artifact checksums, computes every ranking before loading qrels, and
  reports P1/P2/P3 with 95% and Bonferroni 98.33% group-bootstrap intervals. The 95%
  interval is identical to the project `grouped_interval` (tested).
- No transfer-domain inference has run yet; a CPU smoke on smoke inputs is pending.

### 2026-11-30 — R4 amendment: exported router

- Before any full R4 run, R4 now writes `router_model.json` (imputer statistics,
  missing-indicator columns, scaler, coefficients, intercept, internal-dev budget
  thresholds). `routing.adaptive.score_router` reproduces sklearn probabilities with
  numpy (unit test, including a JSON round trip). Output-only change; no pickle.

### 2026-11-30 — T0 transfer-domain audit and T1 protocol freeze

- Added `data/domains.py`, `evaluation/transfer_audit.py` and 4 CPU tests.
  `uv run --frozen python -m temporalproof.evaluation.transfer_audit --output
  artifacts/transfer/t0_audit_v2.json` (95 s); an earlier run gave identical domain sections.
- The first audit rejected Law in the strict adapter (`doc_id` on 10 passages); kept as
  `t0_audit_v0_law_rejected.json`. No model or metric was run on any transfer domain.

### 2026-11-30 — R2b / full fine-tuning run and validation

- `nohup caffeinate -i uv run --frozen python -m temporalproof.evaluation.dense_finetune
  --config configs/experiments/r2b_e5_finetune.json --output-dir artifacts/r2b/full_v3`
  completed: 3 epochs × 146 steps on MPS (about 41 min per epoch). Epoch 3 was selected on
  internal dev. Validation was scored once; the summary is committed as
  `experiments/results/r2b_e5_finetune_v1.json`.
- The chained R3 full run started at 20:09:29, 48 s after R2b finished.

### 2026-11-30 — R4 / adaptive router implementation and smoke

- Added `routing/adaptive.py`, `evaluation/router_r4.py`, `configs/experiments/r4_router.json`
  and 9 CPU tests (407 tests pass in total).
- Smoke: `uv run --frozen python -m temporalproof.evaluation.router_r4 --config
  configs/experiments/r4_router.json --r2b-dir artifacts/r2b/smoke_v1 --r3-dir
  artifacts/r3/smoke_cpu_v3 --output-dir artifacts/r4/smoke_cpu_v2 --smoke --device cpu`.
  The first smoke run aborted on strict parity (CPU vs MPS); smoke now reports mismatches.

### 2026-11-30 — R3 amendment before the full run

- R3 now also reranks the 190 internal-dev queries with the reloaded selected model and
  saves `internal_dev_per_query.jsonl` (fast/deep outcomes, latency) for R4 router
  fitting. Output-only change; training, selection and validation contrasts unchanged.
- CPU smoke `artifacts/r3/smoke_cpu_v3` reproduced smoke v2 numbers exactly
  (dev 0.0702→0.1023, loss 5.7456); reloaded-model dev score equals the selection score.

### 2026-11-30 — R3 / portable cross-encoder fine-tuning setup

- `uv run --frozen temporalproof-fetch-reranker --download` fetched pinned mMARCO
  MiniLM; six asset checksums verified.
- Added `retrieval/portable_reranker.py`, `training/listwise.py`,
  `evaluation/rerank_finetune.py`, the frozen config and 14 CPU tests.
- CPU smoke: `uv run --frozen python -m temporalproof.evaluation.rerank_finetune --config
  configs/experiments/r3_cross_encoder.json --r2b-dir artifacts/r2b/smoke_v1 --output-dir
  artifacts/r3/smoke_cpu_v2 --smoke --device cpu`. The first smoke run exposed a
  pool-contrast key mismatch; it is fixed and tested. Recall@100 equality across arms holds.

### 2026-11-30 — R2b / portable E5 and contrastive fine-tuning setup

- Added `retrieval/portable_encoder.py` (MPS/CPU E5), `training/contrastive.py`,
  `evaluation/dense_finetune.py`, the pre-registered config and 11 CPU tests.
- Smoke: `uv run --frozen python -m temporalproof.evaluation.dense_finetune --config
  configs/experiments/r2b_e5_finetune.json --output-dir artifacts/r2b/smoke_v1 --smoke`.
- Full runs `full_v1`/`full_v2` hit MPS OOM. Added gradient checkpointing, 64-passage
  forward chunks, pad-to-32 and per-step cache release (memory only). A 25-step stress test
  held about 10.3 GiB. `full_v3` was running at commit time.

### 2026-11-30 — R2a / Kiwi morphology BM25 and E5 assets

- Added `korean = ["kiwipiepy==0.25.1"]`; `uv lock` added only kiwipiepy 0.25.1 and
  kiwipiepy-model 0.25.0. `uv sync --frozen --all-extras` installed them.
- `uv run --frozen temporalproof-fetch-encoder --download` fetched pinned
  multilingual-e5-small 614241f6; all six asset checksums verified.
- Added `retrieval/korean_bm25.py`, `evaluation/lexical_comparison.py` and 7 tests.
  `OMP_NUM_THREADS=1 uv run --frozen python -m temporalproof.evaluation.lexical_comparison
  --output-dir artifacts/r2a/run_v1` (331 s). Whitespace arm equals R1 means exactly.
  No test-partition access, tuning or neural inference.

### 2026-11-30 — R1 / error decomposition on development partitions

- Added `evaluation/error_decomposition.py` (pure tie-aware ceiling, confusion and
  oracle-pool rankers; refuses `test`) and 14 CPU tests.
- `OMP_NUM_THREADS=1 uv run --frozen python -m temporalproof.evaluation.error_decomposition
  --output artifacts/r1/r1_error_decomposition_v1.json --per-query artifacts/r1/r1_per_query_v1.jsonl`
  ran in 154 s; a second run to new `_replay` paths is byte-identical (summary and per-query).
- Aggregate summary committed as `experiments/results/r1_error_decomposition_v1.json`.
  No model fit, neural inference, download or test-partition access.

### 2026-11-30 — macOS arm64 environment setup and CPU replay

- `uv sync --frozen --all-extras` installed the unchanged lock on macOS 26.5.1 arm64
  (CPython 3.12.13). `uv run --frozen pytest -q`: 352 passed, 5 optional skips.
  `ruff check .` and `ruff format --check .` pass.
- `uv run --frozen temporalproof-audit --download` fetched the pinned archive; SHA-256
  `a006481f…247ad` matches. Two audits produce byte-identical reports.
- `temporalproof-prepare-split` reproduced the frozen manifest (train2058/validation495/
  test447) without git changes. Single-thread `temporalproof-bm25` validation100: nDCG@10
  0.175959, Recall@10 0.230000, Recall@100 0.393333; `run.trec` and `qrels.tsv` SHA-256
  equal the committed manifest. No new research result, GPU work or test-split use.

### 2026-11-30 — M4.28 / English temporal cues on observed Iota

- Froze diagnostic config6441e160bd35e94349ced3d62311b830525dc2acbceed083c2448b93a715cb69
  with Iota development provenance and Law reserved at the same dataset revision.
- Added visible-text-only lexical/calendar diagnostics with explicit unknowns.
  Features precede published-guidance joins; no date target, validity, route,
  quality scoring, model fitting, download or new GPU work. Reused hybrid IDs.
- Complete query day is a clock-timestamp example; yearless
  mention stays yearless. Retained the distinction from policy-effective targets.
- Four-file replay verified.357 source-enabled tests, Ruff and diff checks pass.
  FINISHED local MLflow50d19032f00245828f1e5dc402cd16dc logs aggregates only.

### 2026-11-30 — M4.27 / TEMPO Iota audit and frozen transfer smoke

- Verified code8731487254e0988eaf2ca4ae3e93ff587fec64d0 and dataset
  1dba7027d0afa628993c6dd794e9b68c657a6fac, schema/terms/source protocol,
  sampled40 document prefixes and all10 main queries; checked all positive IDs.
- Added strict Iota input adapter, bounded checksum fetch/verify, full-corpus
  BM25/dense/hybrid and frozen-model transfer. English gate coverage is zero;
  guide/gold metadata excluded from inference. No new fit or Company test use.
- Inspected original metric/masking code without importing it. Kept masked BM25
  diagnostic separate; no temporal LLM judge or paid API. Documented mismatches.
- Built10372 passage embeddings on RTX5060Ti, replayed from immutable cache.
  Four stable files match.346 source-enabled tests, Ruff and diff checks passed.
  FINISHED local MLflow165b4a90a73d4415bb132d632b423230 logs aggregates only.

### 2026-11-30 — M4.26 / frozen all447 final-test evaluation

- Extended the live collector with explicit final-test selection and verified
  canonical train500 fitting IDs, all447 test IDs/435 groups, disjoint fitting
  groups, unchanged inference hashes and predictions-before-metrics order.
- Primary gated-minus-hybrid interval includes zero. Retained all secondary
  quality/recall outcomes,9 gains/5 regressions, and both full GPU timing runs.
- Exact four-file replay;338 source-enabled tests and Ruff/diff checks passed.
  FINISHED local MLflow a4068517c68040d3820d02ea95d32860 logs aggregates only.
- Marked test outcomes observed; new method selection requires independent
  evidence. No model/rule/threshold adjustment, service or novelty claim.

### 2026-11-30 — M4.25 / frozen final protocol and live GPU train smoke

- Froze corpus/retrieval/model/parser/gate hashes and the primary quality contrast
  in comparison protocol SHA758f3fe4cdd58639b1b5d411df360b039ee0569bac11f0abeabe2876e1ff156b.
- Selected100 remaining-training groups by hash. Independently measured three
  complete retrieval paths with GPU E5 and CPU BM25/FAISS/scorer, rotating order.
  Exact prior hybrid/always ranks and candidate parity verified after prediction.
- Retained negative gated smoke quality and small end-to-end savings. Replayed
  four deterministic files.333 source-enabled tests, Ruff and diff checks passed.
  FINISHED local MLflow faa591d8255f4720a4a1e6cde5d1486c logs aggregates only.

### 2026-11-30 — M4.24 / train-group gate robustness

- Checksum-pinned M4.22 outcomes and split; checked canonical train-only cohort
  membership, group separation, fixed gate parity and candidate Recall100.
- Added prespecified influence, hash-bucket and matched random-budget diagnostics.
  No refit, GPU inference, validation or test scoring. Retained OOF fragility.
- Fixed initial formatting findings, repeated final-source runs at fresh v2
  paths and verified three deterministic files.327 tests and Ruff passed.
  FINISHED local MLflow bf8620b87c8441099628f5856e7f16cf logs aggregates only.

### 2026-11-30 — M4.23 / fixed date gate development validation

- Verified original validation pools, train500 frozen states, parser pins,
  exact always-temporal rank parity and preserved candidate Recall100.
- Applied the exact M4.22 gate without fitting. Six gains/seven regressions;
  hybrid nDCG interval includes zero. Retained validation-derived provenance.
- Measured actual CPU bypass/scoring callbacks and cache construction separately.
  Replayed four deterministic files; all319 source-enabled tests passed.
  FINISHED local MLflow f4aec2e4421746139d661fbbc0568158 logs only aggregates.

### 2026-11-30 — M4.22 / explicit policy-day routing gate on training outcomes

- Pinned source predictions, parser implementations and the single rule.
  Gate sees query text and candidate start dates only. Uses grouped OOF
  train500 scores and frozen remaining-training scores in separate reports.
- Evaluated coverage and quality without new fitting, neural inference or
  validation scoring. Kept retrospective/validation-motivated status clear.
- Replayed five files exactly. Passed316 tests and Ruff checks.
  FINISHED local MLflowbb2f5d68f2e14ff8944c6edd6751f915. Evidence stays local.

### 2026-11-30 — M4.21 / frozen validation495 pair scoring

- Verified M4.20 model and fitting-plan hashes, canonical train500 fitting
  IDs, source validation pool manifest, query selection and date-parser pins.
  Restored the two frozen scorers without fitting.
- Temporal model does not establish a hybrid advantage on validation.
  Kept both the prior positive confirmation and this negative/inconclusive
  outcome. Inspected deterministic largest regressions and gains.
- Matched predictions, metrics and plans in two runs. Verified baseline
  metric parity and unchanged per-query Recall100. Passed314 tests.
  FINISHED local MLflow5edf51bb76694a9ea3464f1e4600cdec. Evidence stays local.

### 2026-11-30 — M4.20 / prospective remaining-train group confirmation

- Selected1458 training queries outside all train500 groups, M4.4 manual40
  groups and M0 first50 record groups. Selection-only plan matches the scored
  run. No outcome-dependent cohort selection. Retained shared-corpus caveats.
- Fitted frozen non-temporal and temporal models on1663 source pairs:
  507 positives and1156 weak examples. Saved states before new GPU retrieval.
  New query judgments enter evaluation after all predictions are saved.
- Positive paired nDCG intervals versus hybrid and matched learned control.
  Two full GPU collections reproduce model states, predictions and metrics.
  Passed309 tests and Ruff. Local MLflowa974a595b1f84ade8c9b7724b05d2780
  FINISHED. Checkpoint hash and protocol are in the confirmation report.

### 2026-11-30 — M4.19 / full-corpus temporal feature scope

- Applied pinned extractors to the shared corpus with no label-dependent
  document population selection. Coverage-only plan and counts match the
  scored experiment exactly. Queries/model supervision remain train500.
- Full corpus lowers mean quality relative to restricted representatives.
  Kept scope sensitivity explicit and chose full corpus for subsequent
  inference-policy checks independently of its lower training score.
- Replayed five evidence files exactly and matched old restricted-control
  metric hash. Passed307 tests and Ruff. FINISHED local MLflow
  `8268ad2a7e6945a490516307a718e7e9`. Evidence remains local.

### 2026-11-30 — M4.18 / availability-only temporal ablation

- Removed the equality column before scaler/model fitting and inference.
  Models have five input columns rather than six. Retained sampling,
  parser pins, document scope and fold membership.
- Measured positive mean marginal deltas with intervals including zero.
  Kept the original hybrid reference and failed promotion gate.
- Replayed four evidence files exactly, matched full-control metric hash
  and verified fitting-set/count equality. Passed305 tests and Ruff.
  FINISHED local MLflow0a36be9965824cd088c695dbd252cfef. Evidence stays local.

### 2026-11-30 — M4.17 / match-only permutation with availability fixed

- Prespecified three permutation seeds and one-known-date-row-only shuffle
  policy before outcomes. Preserved each candidate's availability and each
  query's joint-state counts. Model/fold seed remains1729.
- Replayed all three arms, including complete model and per-query metrics.
  Verified unchanged fitting sets and counts against the actual control.
  Passed303 tests plus Ruff and diff checks.
- The secondary average-control interval is positive. Recorded individual
  seed intervals, primary hybrid uncertainty, repeated-training comparison
  and limited document-scope caveats. Logged aggregate to FINISHED local
  MLflow227084c84ab74280bbfc5f23e0342ffe. Evidence remains local.

### 2026-11-30 — M4.16 / joint temporal permutation control

- Fixed a label-independent per-query permutation before fitting, moving the
  two temporal indicators together. Model, sampling and grouped folds match
  the actual-feature control. Training and held-query features share the
  same deterministic assignment policy.
- Shuffled model returns near the non-temporal baseline. The secondary
  actual-vs-shuffled interval is slightly positive, with a near-zero lower
  bound. Recorded single-permutation and repeated-train-comparison limits.
- Replayed four evidence files exactly and reproduced prior actual-control
  metric checksum. Passed301 tests and Ruff checks. Logged aggregate to
  FINISHED local MLflowab012bb9026a4b1fbbd922461b46c34f. Evidence stays local.

### 2026-11-30 — M4.15 / learned explicit policy-date features

- Pinned both date parsers and the M4.6 population. Encoded unknown dates
  with availability0, known nonmatches with availability1/match0.
  Retained all model, weak-sampling and grouped-fold settings.
- Temporal model has a positive matched-control interval, while its primary
  hybrid comparison includes zero and the promotion gate fails. Kept both
  findings and development/multiple-comparison limitations in the report.
- Replayed four full evidence files exactly and matched non-temporal control
  metrics to their prior checksum. Passed299 tests and Ruff checks.
  FINISHED local MLflow6cfe5279e20448ec8216a7087d8926f1.

### 2026-11-30 — M4.14 / text and retrieval feature ablations

- Fixed two feature ablations with the preceding sampler and model. Three
  arms share fitting queries, held groups and label counts. Text features
  exclude rank/RRF and retrieval features exclude text similarities.
- Both new arms replay plans, models, per-query metrics and summary exactly.
  The full control matches its prior per-query hash. No arm passes the
  hybrid promotion gate. Passed297 tests and Ruff checks.
- Logged metadata aggregate to FINISHED local MLflow
  `268c5fd734e24618884ce1f8a0d601b6`. Evidence remains local.

### 2026-11-30 — M4.13 / controlled rank-stratified sampling

- Fixed four rank bands and SHA256 selection before scoring. All alias and
  duplicate-text exclusions remain active. The model and features follow M4.12.
- Two stratified runs replayed plan, model, per-query metrics and summary exactly.
  Re-executed top sampling and matched the old per-query hash. Fit-pair counts
  match across recipes. Feature means and coefficients support rank-sampling bias.
- OOF primary remains inconclusive versus hybrid. Validation/test stayed outside
  this stage. Passed295 tests and Ruff checks. Local aggregate logged to FINISHED
  run4f9a511d36b24998ac844b8f8e51a7df. Evidence remains local.

### 2026-11-30 — M4.11–M4.12 / training pairs and first grouped learned reranker

- Audited original published train positives against frozen train500 pools.
  Removed positive-text aliases from weak examples using own-query labels.
  Protected groups with deterministic five-fold splits.
- Evaluated a fixed scaled logistic pair classifier within training folds.
  Every held query is scored by a model fitted on other groups. Strongly
  negative nDCG delta is retained, alongside the unchanged candidate recall.
- Verified byte-identical audit and learner replays, including fitted model
  coefficients and per-query metrics. Passed293 tests, Ruff and diff checks.
  MLflow audit63926fc4dcde4ef9ac8edf67532acb16 and
  learnerf900bb6410f642d19b139f1e4dc4e83d are FINISHED.
  Source and aggregates remain local.

### 2026-11-30 — M4.10 / protected hybrid-prefix candidate union

- Pinned both ranking sources and the 50/100 union construction before scoring.
  Used the previously collected GPU results. No new model job was necessary.
- The primary Recall100 interval contains zero. Logged 37 added and 23 displaced
  positive occurrences. Byte-identical replay includes complete candidate IDs
  and per-query metric rows. All 290 source-enabled tests passed.
- Local MLflow `1fea5bcfb106480c96a7c9ddd29b8df2` is FINISHED.
  The aggregate contains summary and file hashes. Full commands and limitations
  are in the [report](../m4_candidate_union_report.md).

### 2026-11-30 — M4.9 / fixed character-trigram lexical replacement

- Reused BM25 through transformed copies of corpus text and normalized queries.
  Fixed NFKC/casefold/whitespace removal and trigram width before outcomes.
  Both RRF inputs and output use top100. No tokenizer grid was evaluated.
- Verified original baseline rank/score parity on all 500 queries in two GPU
  collections. Plans, rankings, per-query evaluations and summaries replayed
  byte-for-byte. Timing files retain each measurement.
- Recall100 interval includes zero and the train gate failed. Recorded both
  the 16 rescued queries and 18 queries losing all positives. nDCG10 declined
  in mean. Kept validation and test outside this experiment.
- Passed 288 source-enabled tests and Ruff checks. Exported metadata aggregate
  to local MLflow `4e29d89c11bd4243a919667b4631db07`. Source and results
  remain local, alongside pending M4.8 changes.

### 2026-11-30 — M4.8 / RRF input depth at fixed candidate budget

- Ran two independent GPU query-encoding collections using the original E5
  cache. Verified all 500 original rankings and scores and exact replay of
  the expanded rankings and quality. Passed 286 source-enabled CPU tests.
- The primary Recall@100 interval included zero. nDCG@10 moved from 0.197016
  to 0.198408 with a paired interval including zero. None of the 14 recovered
  queries had a judged positive in top10. The experiment stayed on train.
- Logged the aggregate to local MLflow `aa24a48bd0c146beaeb22b9b0e0b76dd`.
  Commands and measured CPU fusion overhead are in the
  [candidate coverage report](../m4_candidate_depth_report.md).

### M4.7 / exact policy-start match on train500

- Measured overlap before evaluating the predeclared highest-match one-position
  promotion within ranks 2–20. Retained the cached candidate scores and qrels.
  Compared unchanged hybrid and insertion day on the same eligible documents.
- Three gains and three regressions relative to hybrid. Recall@100 was preserved
  per query and the positive lower-bound gate failed. Validation and test remain
  closed for this candidate. Local MLflow `ccf627f04f834f808cbecd1734e72cc8`.
  Two runs matched byte-for-byte. Full protocol in the
  [report](../m4_exact_start_report.md).

### M4.6 / training passage rule-start audit

- Fixed the sample at 40 passages using seed 1729. Removed normalized text shared
  with either held-out partition and deduplicated train text by lowest document ID.
- Froze the passage extractor and exported coverage only. The 16 anchors in the
  inspected sample and 5,515 in the full audit are heuristic extracted statements.
  The published corpus lacks applicability judgments.
- Verified exact aggregate replay, 282 tests and local metadata-only MLflow run
  `8b1c724c338047ebb5580e2c5c54c849`. Commands and scope are in the
  [report](../m4_document_time_audit_report.md).

### 2026-11-28 — M4.5 / frozen train500 QET-only ablation

- User requested separate experiment commits/push and next stage. Pushed M4.3 as
  `c429668` and M4.4 as `2b92b47`; index source snapshots exactly matched the recorded
  final experiment source hashes. No raw/source/weights or local MLflow store committed.
- Kept the M4.4 parser/module and frozen contract unchanged. New qrel-free explicit-QET
  entry point shares the existing native kernel, preserves the old API/diagnostics and
  original query/granularity/document fallback/coefficients. Pure policy returns original
  fast order/scores on abstention; never passes None into an insertion fallback.
- New train-only fixed config/collector,20 synthetic/opt-in cases, aggregate/export and
  local logging scripts/report. Source top100 restricted original-corpus axis; no new
  full-corpus score collection. Before outcomes fixed primary gate and two diagnostic
  controls: native-fast ties and native auto with same text-selected bypass.
- Train500/493 groups: fast0.1970158265, native-fast0.1962082482, native-auto0.1641136016,
  same-bypass-native0.1929177586, role-QET0.1944454822. Primary−0.0025703443 interval
  [−0.0075911697,0.0010854833],8/9/483. Gate requires positive mean/lower bound; fails.
  New QET versus same-bypass-native+0.0015277235 interval[−0.0037393051,0.0066243556].
  Versus all-query native+0.0303318805, predominantly bypass, not proven date accuracy.
- 63 selected (26 as-of/37 policy),55 point changes;437 original fast ranks/scores exact.
  Candidate pools and Recall1000.4264333333 preserved;211/500 lack positive in pool,
  including25/63 active. No candidate/qrel filtering or inferred document event metadata.
- Original unchanged auto body in a private namespace matches500 native and63 override
  top10s. An access-forbidden sentinel reaches first metric boundary without benchmark
  gold; original oracle cannot run. All2500 prefix metric cells match reviewed helper.
- Two CPU cached runs at `artifacts/m4/qet_ablation_train500{,_replay}_v1` have20 byte-
  identical non-timing files (complete ranks/scores, metrics, decisions, config/plan).
  Three timing files retained separately; export verifies current source/means/evidence.
  Incremental callback mean/p50/p95: native0.579/0.576/0.661 ms, role0.168/0.094/0.686 ms,
  serial concurrency1/thread1/three warmups. Excludes retrieval, I/O, parity and metrics;
  not live service timing or a new GPU benchmark. Reused existing GPU candidate results.
- Inspected three largest regressions428/2340/2262 and gains2194/1404/1997; raw text stays
  ignored. Observations include multiple query-date roles, later-inserted leading gold,
  changed semantic focus and near-identical unjudged passages. Q1404 has unchanged QET;
  do not attribute every gain to parser quality. No new judgments or post-outcome tuning.
- Source47a453949af1b9e9038fa035a5dd42036e47f0ff80ee6a5c9f9a981a0a03e1af,
  config8b63a18da3c37806eb776bac81d420ff68a2ece4fa99d7b5e153a918d06a3e65,
  manifest8b1b4c6c613249b87b1901b136d538ac0f802019bbe4204ecc698c87804de056;
  parent2b92b47 with recorded dirty implementation. Frozen policy remains
  f9d4cf0912c5f8300276cbec7207322ef0d6f6af70ee858ef9ad7799f290a162.
- 262 source-enabled CPU tests pass; default257 pass/5 optional skips; lint/format/diff
  checks pass. Existing SQLAlchemy third-party warning only. Local metadata-only MLflow
  `f76c35e84ca5423384869823fc830c57` FINISHED; repeated import same ID. Six explicit
  metadata files plus aggregate, no raw query/diagnostic/inspection text, ranks or qrels.
- No new validation/test, GPU inference, model download, training or default adoption.
  Keep negative candidate and fast reference. Next audit document effective-date roles
  on train, without conflating insertion/applicability; policy frozen before new scoring.
  Exact commands and limits in [report](../m4_qet_ablation_report.md).


### 2026-11-28 — M4.4 / train-only date roles and frozen QET ablation

- Completed the next small research increment after native-reference regression. Read
  forty deterministic train-group representatives and their derived annotations; no
  validation/test query-role parsing, new judgments or retrieval evaluation in this task.
- Added pure `retrieval/query_time.py`, typed `evaluation/query_time_audit.py`, fixed
  train config,36 synthetic cases, explicit aggregate/export and local logging scripts,
  metadata-only result and report. No changes to upstream files, old reference adapter,
  existing retrieval/reranker outputs, dependencies or split. No new neural/GPU job.
- Date rules preserve NFKC spans, calendar resolution, missing-year/invalid uncertainty;
  precise as-of precedes policy, ambiguity/comparison/coarse targets abstain. No insertion
  year/current-date fallback. Abstention means fast, not calling a fallback reranker with
  None. Month/year extents describe text resolution, not legal-validity intervals.
- Train2058:4,485 mentions,14 missing-year; source QET employment cue1,478, only employment
  1,174. These are heuristic matches, not role accuracy or error-rate gold. Selected267,
  bypass1,791; source agreement51/difference216 among selected; later-than-query-insert97
  not clamped. Sample selects4/40; mixed local wording causes extra abstention, documented.
- Cached train500 source pinned; top100 unchanged.50,000 candidate occurrences,25 unknown
  insertions,12,672 later/equal insertions; event-time metadata absent. Original train
  associated20,580 passages have25 unknown insertion strings. No validity/filtering claim.
- Final v2 handles timezone suffixes attached to Korean words; six synthetic cases
  cover spaced/attached forms. v1 artifacts/aggregate retained; all per-query annotations
  and summaries identical to v2. Earlier local run ad8503d34b964cf5aeee6d20778fce85 remains separate.
- Original and replay artifacts at `artifacts/m4/query_time_roles_train{,_replay}_v2`:
  all seven manifested files and manifest byte-identical. Source5077e97ff9237bab3f5629cee5f73e54db5b86ef64bc394525a62063e720ec6d,
  manifest 823be6ec0589e7b1797e5bb16da457bc7e147f58f237987bddcd132ccf0c3598,
  frozen policyf9d4cf0912c5f8300276cbec7207322ef0d6f6af70ee858ef9ad7799f290a162.
  Parent c71b035 with existing M4.3 plus current work uncommitted; full file hashes in manifest.
- Verified242 CPU tests with reviewed-source integration; normal238 pass/4 optional skips.
  Ruff lint/format and diff checks pass. Existing SQLAlchemy deprecation warning only.
  Tests include independent role/calendar/uncertainty cases, schema consistency, held-out
  exclusion, label/answer invariance, deterministic grouping and no timestamp filtering.
- Metadata-only local MLflow `3399daba47cb48198c4f02c7059f962b` FINISHED; repeated import
  same ID. Five explicit metadata files plus aggregate, no raw query/date/inspection
  annotations. Export verifies current implementation and exact replay. No quality/
  latency/VRAM claims. Exact commands and pins in [report](../m4_query_time_audit_report.md).
- Froze next train500 comparison: fast/native auto/QET-only override + fast abstention,
  all other factors unchanged; verify native parity before interpreting full-qrel
  paired group deltas. No grid, new fit, validation/test or whole-paper reproduction.
  No commits/pushes in this task.

### 2026-11-28 — M4.3 / native TimelyRAG code and GPU E5 transfers

- User requested continued stages with GPU. Followed agreed official-baseline priority:
  reproduce pinned automatic-alpha code on matched local validation, with CUDA E5 dense/
  hybrid extensions. BGE-M3 assets are absent; no new large model download or claimed
  paper-backbone parity. Only five small source/config text files fetched at the already
  audited commit; all ten reviewed files pinned in `configs/datasets/timelyrag_reference.json`.
  Original source/data files remain unmodified and ignored; license status unresolved.
- New modules `retrieval/timelyrag.py`, `evaluation/timelyrag.py`; config,18 CPU cases,
  explicit analysis/plot/local-log scripts, report and two metadata aggregates. Core
  baseline enums now allow native reverse-argsort ties/auto method. An explicit callback
  is required for native ties; ordinary BM25 cannot silently claim the new tie behavior.
  Existing configs pass. No dependency changes or hidden pipeline/model-wrapper downloads.
- Execute unchanged reviewed helpers, only original numeric config AST assignments and
  unchanged two retrieval free-function ASTs for parity; avoid config mkdir, FlagEmbedding
  import and unused neural constructor. Absolute helper module names restored after load.
  The own adapter has no qrel argument; no current-query gold enters automatic alpha.
- Config SHA **062e6a9d5379672152e76e5d8ec0a87107cbe84068b1919bfe8c60681d69e966** before
  outcomes: seed1729, validation495, source top100/K10, BM25 defaults, fixed source heuristics,
  E5 FP32/eager/TF32-off/max512, three warmups/concurrency1. Primary BM25 auto vs native
  BM25; E5/hybrid secondary. No fit, targets, model/alpha selection or benchmark oracle.
- Preserved original NumPy reversed argsort, not previous doc-ID ties. Old/new hybrid
  score maps/candidate sets match for all495 queries; ties change nDCG on11 and Recall10
  on2. Native mean0.198335 differs from old0.198972 only by ties. New paired deltas use
  the matched new native baseline. Both full-qrel and source prefix-normalized nDCG/MAP
  are exported separately; no direct paper leaderboard comparison is claimed.
- Primary full-qrel BM25 **0.1546205380 → 0.1468118910**, delta **−0.007809**, group
  interval **[−0.017143,0.002364]**, gains/regressions/same **56/74/365**. E5 **0.1410652672 →
  0.1315464792**, delta **−0.009519**, interval **[−0.021288,0.002741]**,59/71/365.
  Hybrid **0.1983352490 → 0.1732025258**, delta **−0.025133**, interval
  **[−0.037790,−0.012204]**,53/95/347. Primary/E5 inconclusive; hybrid negatively shifted.
- Source prefix nDCG base→auto: BM25 **0.217608→0.208895**, E5 **0.205982→0.190062**,
  hybrid **0.275678→0.240788**. Candidate Recall100 unchanged per query at **0.368923/
  0.362357/0.417744**. Official metric functions match within1e-12 on every query.
- Native QET extraction succeeds on491/495, but takes finest/first expression without
  role disambiguation. Explicit document event times0; malformed insertions47 stay unknown.
  Source DIT>=QIT yields NaN distance, then neutral affinity .5; no hard exclusion. Unknown
  distance candidates BM25/E5/hybrid **12552/11229/12321**, later/equal insertions
  **12518/11202/12290** out of49500. Preserve qrels and unknown semantics; no valid-time gold.
- Original free-function auto top10 matches the adapter on36 synthetic cases and all
  **1485 real query/backbone pairs**. Real parity stops at the first metric boundary,
  before best-alpha, without changing ranking/helper code or labels. Source oracle runs
  only on synthetic fixtures. Cached CPU replay matches complete top100 scores/order/
  alpha/diagnostics, metrics and paired intervals;495 full BM25 score vectors recomputed.
- GPU collection v1/v2 retained, full score matrices/TREC/qrels/configs/alpha and quality/
  group intervals identical. Final v2 adds only native-callback guard and actual build
  telemetry. Original source preserved at ignored `artifacts/m4/timelyrag_reference_source_v1`;
  source snapshot **d07f1e3dc413d4ff20d64fb9ebcd238af161ac6f7e3851eb6a87cb7e1ccebef4**.
  Final source **be142ff248e360c2d016d1f3d48af7745a78987ba2eb907290f518eaa43b3a9b**,
  based on `c71b035` plus recorded stage changes; manifest
  **7be604b950735ad4993b07b0c06d8d65214a5c26df50401869f72345c6ff751c**.
- Final fast means/p95 ms: BM25 **71.044/104.421**, GPU E5 **9.814/10.360**, GPU hybrid
  **87.140/121.217**. Incremental temporal means/p95 **3.437/4.403**, **2.526/2.702**,
  **5.718/6.064**. Includes adapter date parsing/diagnostics/pool checks; not original-paper
  timing boundary. Stage sums74.481/12.341/92.858 are modeled, not live pipeline latency.
- Actual build BM25 **218.283 ms**, FAISS **85.584 ms**, hybrid sum **303.867 ms**, excluding
  cached encoding. Source cache reused; final query-stage E5 allocator **459.794/486 MiB**
  allocated/reserved, zero at token cap. No host/process peak/service-throughput claim.
  An additional independent CPU build profile has separate scope in the aggregate.
- **206 CPU tests pass** with `TEMPORALPROOF_REFERENCE_TESTS=1`; default **202 pass/4 optional
  source cases skip**, both executed. Coverage: source hash checks, old/new config contracts,
  namespace restoration/no config side effects,36 native parity cases, unknown/equal/later
  neutrality, counterfactual labels not changing rankings, unchanged pools/no test scoring,
  native callback guard/JSON. Ruff lint/format and diff checks pass. Existing SQLAlchemy
  third-party warning only. No neural inference/network in normal unit tests.
- Commands: `uv run --frozen --extra tracking --extra dense --extra routing` with thread1/
  offline flags for `python -u -m temporalproof.evaluation.timelyrag`; initial/final outputs
  under `artifacts/m4/timelyrag_reference_validation495_v1` / `_v2`; explicit analyzer with
  `--earlier-run`, plot/logger scripts and test commands in the [report](../m4_timelyrag_reference_report.md).
  Final aggregate `experiments/results/m4_timelyrag_reference_validation495_v2.json`; initial
  aggregate retained. Final PNG/SVG inspected and stored locally. Source/data/model hashes intact.
- Final MLflow comparison **e4bcabb2988340e49c9d976d3b27d8b5**, plus six validated stage runs,
  all FINISHED. Native/auto IDs: BM25 **cdbfa0067f0d43b6a17153148e60ba12** /
  **599fef4087d942e9aceb38486d526d5e**; E5 **37c08effa69844fbaba3f6e2edb92d19** /
  **b19b4149ea7542ff96d5e6a77a142738**; hybrid **8c6c806c96e548c8be0fad288fe618c4** /
  **5f2a89dcc6b74678a2cb5c2c3da19b78**. Five root metadata artifacts plus aggregate/figures;
  standard stage allowlists exclude failure text; no full score matrices/model weights uploaded.
  Initial seven runs remain separate; final repeated log returns the same seven IDs.
- Handoff: preserve negative/inconclusive code-baseline findings and hybrid reference.
  Next audit query-event-role extraction/fallback on train before further router fits.
  Exact paper/backbone/full-benchmark reproduction, independent transfer and final test remain
  unrun. No default adoption, generation/API/UI, new fit or commit/push in this task. ADR-020.


### 2026-11-27 — M4.2 / failure audit and conservative rank-blend experiment

- User approved the proposed error analysis / train-only blend experiment. Added pure
  `retrieval/rank_blend.py`, independent cached evaluator, predeclared config, 21 synthetic
  CPU cases, explicit aggregate/figure/local-log scripts and a full report. No dependency/
  model/raw-label changes, neural inference/downloads or new router fit/targets.
- Source evidence remains immutable: train manifest `b3f0738a8e635f09930ae7aff8dfd368502ba73695c56fcedffe2a3f1d213049`,
  validation manifest `9d89e4079b6744f87001023c12df13073dd08550a9ace13037d34e84bb463892`.
  Root/child outputs, canonical selections/groups, official qrels, candidate membership,
  finite scores/costs and nDCG/Recall replay are verified. Test partition explicitly refused.
- Candidate coverage no/some/all positives: train **211/147/142**, validation **211/152/132**.
  Offline within-pool oracle mean nDCG ceilings **0.461027/0.453718**, never a feature/policy.
  On validation full-coverage queries raw deep still regresses **0.478254 → 0.359584**;
  partial-coverage **0.232643 → 0.171530**. Raw deep displaces **106** positive passages
  from top10; promoted top1 originally outside fast top10 on **194** queries.
- Local text inspection covers five largest gains/regressions per partition. Illustrative
  requested-period/condition/scenario mismatches (705/2449/1132) and a plausible unjudged
  cross-query answer (2351) are exploratory observations, not new gold/error-class labels.
  Preserve unjudged-as-zero metric convention without claiming semantic irrelevance.
  Raw inspection text stays ignored and is excluded from public aggregate/local logging.
- Predeclared config SHA `adf67b8e29b4039fa7bd879006b8ede1a67fef372dfa749ab898335f0e8a2c41`.
  Score=(1-w)/(60+fast rank)+w/(60+deep rank), tie doc ID ascending, grid **0/.05/.10/.20/.30**,
  smaller-weight tie tolerance1e-12. Zero is exact fast bypass; any positive weight still
  needs the full deep pool. Pure raw scores can change scale without affecting fusion.
- Reused seed1729/five grouped folds on train500/493 groups. Select weight on other
  training groups only, then evaluate held-out queries. Fold weights **.10/.20/.20/.10/.20**;
  sizes101/100/100/101/98. All-train final **.20** checkpointed before validation loading.
  Validation evaluates one new weight only. Hypothesis was designed after seeing earlier
  negative development validation; no fresh independent validation or final-test claim.
- Primary OOF all-query blend nDCG **0.1963544563**, hybrid **0.1970158265**, delta
  **−0.000661**, interval **[−0.006120, 0.005015]**. Train in-sample best .20 reaches
  0.198126; this small gain does not survive OOF. OOF gains/regressions/same **53/59/388**.
- Frozen validation all-query blend **0.1963512337**, fast **0.1989722759**, raw deep
  **0.1485609360**. Delta vs fast **−0.002621**, interval **[−0.008260, 0.003274]**;
  vs raw deep **+0.047790**, interval **[0.032093, 0.065265]**. Regression count drops
  123 → 55, but no superiority to hybrid is established. Recall@100 remains0.417744.
- Secondary old-route transfer: logistic49 **0.1993711006**, agreement49 **0.1986563447**,
  random49 **0.1988002934**. Logistic vs fast **+0.000399**, interval **[−0.001881,0.002920]**;
  vs original same-route deep **+0.008625**, interval **[0.001906,0.016005]**. This reduces
  the old policy's damage, not a newly trained-router result or a new primary. All source
  old routes stay unchanged; no deep outcome enters a routing feature/decision.
- Costs are reused source-stage sums, exclude unmeasured new fusion/router overhead and
  are not live means/p95/throughput. Validation fast/all-query blend/logistic transfer
  source means **87.299/1220.241/186.382 ms**; the last excludes the old 0.009056 ms
  router microbenchmark. No new speedup/VRAM claim. Group intervals use2000 resamples,
  conditional on selected folds/weights without refitting; secondary contrasts exploratory.
- Evidence `artifacts/m4/rankblend_train500_v1` and complete `_replay_v1` are byte-identical,
  including manifests, inspection, selection/OOF/summary. Source snapshot
  `29acfcd9a5f830c4427f96a98c313d8e6706a12a62d9c853916948ffdeb3e707`, based on `9a5e7a6`
  plus uncommitted stage changes. Manifest `97e0d19f35f82b6cf128d1ed07b3178b5ad523386000735cbc7b499144f0e1fa`;
  pre-validation checkpoint `6e76f196f56cfa83195ab2f3e32d4f47b59825aefad534509fcdc1a0fce397d9`.
- **188 CPU tests pass**; Ruff lint/format/diff checks pass. Cases include held-out-label
  counterfactuals, group crossing, invalid grids/pools/scores/ranks, official-qrel integrity
  after rehashing, fixed-pool coverage, ties/scale invariance, exact zero bypass/JSON and
  one validation weight. Existing third-party SQLAlchemy warning only; normal tests CPU/offline.
- Commands: threaded `uv run --frozen --extra tracking --extra dense --extra routing pytest -q`;
  Ruff checks; `python -m temporalproof.evaluation.rank_blend` for original/replay;
  `experiments/analyze_rank_blend.py`, `plot_rank_blend.py`, `log_rank_blend.py`. Full exact
  arguments in [report](../m4_rankblend_report.md); aggregate at
  `experiments/results/m4_rankblend_train500_v1.json`. Figure PNG/SVG inspected; v2 only
  clarifies tick labels, preserving original measurements/figure too.
- Local MLflow FINISHED **93c50c8dd83842caba35022102083b74**, idempotent second log same ID;
  seven explicit metadata files plus aggregate/figures, no raw source/qrels/weights.
  Tracking sidecar excluded from immutable manifest. No commit/push in this task.
- Handoff: ADR-019 / report. Hybrid remains reference. Next evaluate new train-only
  utility targets/router for the blended path, with fold-local weight selection. Candidate
  coverage remains a separate controlled-study need; no default adoption or final test.


### 2026-11-27 — M4 / frozen train500 router on complete development validation

- User approved the proposed validation495 stage with GPU. Implemented separate
  `evaluation/router_validation.py`, predeclared config, synthetic CPU contracts and three
  explicit analysis/plot/local-tracking scripts. Shared fast collector now respects its
  declared train/validation partition; the pilot's train-only validator is preserved.
  No new dependencies, model downloads, fitting, calibration, threshold selection or
  validation training targets. Final test remains unevaluated.
- Frozen training manifest `1ec906f15ff132ccda05f1172c169c68f5d2ffa243f6fd6541d1e2aa5784982a`,
  final model `4a8d3265bf6545640a14060a76cfc67872e4e70d0b8dcd875777310b19d60755`.
  Guards verify seven training output files, canonical train groups/IDs and original
  feature/predictor code. All retrieval settings match train500 except query name/count/
  partition. Decisions/scores/model/features/config/plan are checkpointed before deep.
- Full validation: **495 queries / 462 groups**, corpus **30,000**, top100, unchanged
  full-positive qrels. Single frozen model ranks whole cohort; primary floor(.1*495)=49
  calls, matched seeded random/agreement. OOF still uses within-fold ranking. All original
  0/.1/.25/.5/1 budgets and fixed rules retained, with no post-hoc primary switch.
- Completed evidence `artifacts/m4/router_validation495_v2`, source snapshot
  `5c83e6deccd2613780e5beadf1ece564cb954d6a089eb7dc5e1880eb200bdcf8`, based on
  `285d454` with the recorded uncommitted changes; source stayed fixed during collection.
  Manifest `9d89e4079b6744f87001023c12df13073dd08550a9ace13037d34e84bb463892`.
  Original train500 source/model artifacts remain unchanged.
- Primary nDCG@10 **0.1907460447**, hybrid **0.1989722759**, agreement **0.1988169608**,
  random **0.1945732572**, always-deep **0.1485609360**. Primary Recall@10/20/100
  **0.238384/0.289226/0.417744**. All policies preserve candidate Recall@100; **211**
  pools have no gold. Full-deep gains/regressions/unchanged **54/123/318**, primary calls
  **11/17/21**. Both candidate failure and harmful reranks need investigation.
- Primary vs hybrid **−0.008226**, group interval **[−0.016980, −0.000566]**. Vs random
  **−0.003827**, interval **[−0.013632, 0.004883]**; vs agreement **−0.008071**, interval
  **[−0.017396, 0.000287]**. Conditional 2,000-group bootstrap, fixed predictions/no refit;
  matched-control intervals include zero. Negative primary development result, no learned
  superiority or independent final-test claim. Prior model-selection validation100 included.
- Timings, concurrency1/three warmups/FP32/batch16/max512 unchanged: fast mean/p95
  **87.299/122.577 ms**, incremental deep **1132.942/1516.032 ms**. Feature extraction
  mean **1.801 ms** already included in fast. Warm numeric/parsed-model CPU routing mean
  **0.009056 ms**. Modeled primary/fast/agreement/all-deep means **186.391/87.299/200.530/
  1220.241 ms**; not measured live routed p95. Full deep profile has **49,800** pairs
  including warmup and zero at max length.
- Allocator peaks allocated/reserved: completed-run E5 query stage **459.794/486 MiB**,
  deep **2706.176/4590 MiB**; residual bytes between collected model references **9,568,256**.
  Full corpus cache was newly encoded in first attempt (**32.340 s**) because the routing
  extra changed the lock fingerprint; the completed run reused it. No numerical package/
  model change. Completed cached BM25/FAISS build **314.344 ms**, excludes original encoding.
- The first `router_validation495_v1` attempt was deliberately interrupted during deep
  after inspection found NumPy count serialization would fail at report writing. Preserved
  its artifacts/log without complete deep/policy results. Fixed integer conversion and
  added JSON serialization contract before restarting. Both attempts have exact identical
  config/model/features/decisions/router scores; no outcome-driven change. Only `v2`
  completes the full deep run. No second complete 495-query GPU replay.
- Verification: all root/child hashes, unchanged source/training model, exact CPU scores/
  decisions/summary/group intervals, plus original validation100 **both fast/deep scores,
  ranks and qrels** match old M2/M3. Scientific PNG/SVG generated and visually inspected.
  Aggregate `experiments/results/m4_router_validation495_v1.json` includes numeric failure
  cases and exploratory metadata slices without benchmark text or model parameters.
- Validation commands (full invocation/flags in the report): `uv run --frozen --extra
  tracking --extra dense --extra routing pytest -q` with OMP/MKL/OpenBLAS=1;
  Ruff lint/format; `python -u -m temporalproof.evaluation.router_validation --output
  artifacts/m4/router_validation495_v2` with offline/thread flags;
  `experiments/analyze_router_validation.py`, `plot_router_validation.py`,
  `log_router_validation.py`. **167 CPU tests pass**, with existing third-party SQLAlchemy
  deprecation warning. No GPU inference/network in ordinary tests. No final test/load test.
- Local MLflow FINISHED: fast **536e5d8412a84faeb8faf98ac84b78d1**,
  deep **fa31b63560844d8581b7c68b7bae53eb**, router **d3258e57ad3a43709832aa94b3a1c499**.
  Seven explicit metadata artifacts plus aggregate/PNG/SVG; no raw failure text or model
  weights. Second log returned exactly the same three IDs; tracking sidecar excluded
  from immutable source manifest. No remote tracking, commit or push in this task.
- Handoff: see [report](../m4_router_validation_report.md), ADR-018. Keep hybrid as fast
  reference. Inspect failures to predeclare a train-only next experiment; do not advance
  to M5/final test or claim temporal/learned superiority from this result.


### 2026-11-27 — M4 / first grouped-OOF logistic router on train500

- Goal: expand to 500 train queries and fit a regularized simple router with preprocessing
  isolated within groups/folds. User explicitly approved the proposed stage/GPU use.
  No new model download, paid API, reranker training or validation/test outcome evaluation.
- Data collection: predeclared train500 config, fresh full 500-query run from clean detached
  `30945ffaf14d91f53c151630b882be5031464060` / source snapshot
  `eaff8985ec0882614d9bdf417f9ac5cae4170c1da1193ac0bfc191247e770bf7`.
  Temporary worktree `/tmp/temporalproof-m4-data-lzr2rgu1` isolated the collector while
  router code evolved in main. Explicit absolute archive/split/model/cache/output paths;
  main environment numerical versions matched the original lock. Temporary clean worktree
  removed after completion. Original data outputs remain immutable.
- New files: train500/router configs, `routing/learned.py`, `routing/cross_validation.py`,
  `evaluation/router_cv.py`, 17 CPU cases in `tests/test_router_cv.py`, report/aggregate
  and explicit analysis/plot scripts. Add routing extra pinning sklearn 1.9.1 and CLI;
  no numerical package upgrades. Offline lock attempt lacked cross-platform metadata;
  normal `uv lock` succeeded, retaining package versions. Environment synced only after
  the running GPU collector finished. Source model states are JSON, not pickle.
- Router controls predeclared before data inspection: seed 1729, five shuffled GroupKFold
  folds; median/indicator/empty-column preservation + scaling + balanced LBFGS C=1,
  tolerance 1e-6/max 2000. Full 15 fields / no-explicit-temporal 9 fields at penalties
  0/0.01/0.05; primary full/0 at a per-fold 10% query cap. Threshold .5 and all budget
  points remain diagnostics. No hyperparameter or decision-threshold search.
- Guards: source hashes/archive/split/config/clean commit, pre-deep checkpoint, exact
  canonical train selection/groups and source outcome/time consistency. Feature schema
  rejects labels/IDs. Imputer/scaler/class weighting/model see training-fold rows only.
  Budget ranking uses only this held-out fold's scores; other folds' models may have
  seen its labels, so no global OOF quota ranking. Quota never uses actual deep cost/gain.
- Commands executed:

  ```bash
  uv lock
  uv sync --frozen --extra tracking --extra dense --extra routing --group dev
  uv run --frozen --extra tracking --extra dense --extra routing ruff check .
  uv run --frozen --extra tracking --extra dense --extra routing ruff format --check .
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen --extra tracking --extra dense --extra routing pytest -q
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen --extra tracking --extra dense --extra routing temporalproof-router-cv --pilot-run artifacts/m4/company_policies_train500_v1 --mlflow --output artifacts/m4/router_train500_groupcv_v1
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen --extra tracking --extra dense --extra routing temporalproof-router-cv --pilot-run artifacts/m4/company_policies_train500_v1 --output artifacts/m4/router_train500_groupcv_replay_v1
  uv run --frozen --extra tracking --extra dense --extra routing python experiments/analyze_router_cv.py --run artifacts/m4/router_train500_groupcv_v1 --replay artifacts/m4/router_train500_groupcv_replay_v1 --data artifacts/m4/company_policies_train500_v1 --measured-on 2026-11-27 --output experiments/results/m4_router_train500_groupcv_v1.json
  uv run --frozen --extra tracking --extra dense --extra routing python experiments/plot_router_cv.py --results experiments/results/m4_router_train500_groupcv_v1.json --output artifacts/m4/analysis/router_train500_groupcv_verified.png
  ```

- GPU collector used `PYTHONPATH=<clean-worktree>/src <main>/.venv/bin/python -m
  temporalproof.evaluation.pilot --config <main>/configs/experiments/m4_train500_company_policies.json`
  with explicit main-workspace inputs/output and offline/thread flags, cwd=clean checkout.
  The model/data/config pins and exact source fingerprints are preserved in its plan.
  Collection ran without tracking initially to avoid logging into the temporary checkout;
  completed runs were subsequently imported through the main local client with a separate
  tracking sidecar. Original collection summary/manifests were not rewritten.
- Data: **500 queries / 493 groups**, fold sizes **101/100/100/101/98**. Fresh original
  100-query prefix has identical fast/deep scores/ranks to the earlier replayed pilot;
  no second full 500-query GPU run performed. Quality fast **0.1970158265** / deep
  **0.1625966082**, 71 gains/121 regressions/308 unchanged, 211 pools with no gold.
  Positives at penalties 0/0.01/0.05 **71/71/67**. Existing corpus cache reused.
- Primary OOF: **49 calls (9.8%)**, nDCG@10 **0.1989288156**, Recall@10/20/100
  **0.249300 / 0.301100 / 0.426433**; 15 beneficial/13 harmful calls. Delta vs fast
  **+0.001913**, group interval **[−0.006638, 0.010611]**. Exact per-fold cap controls:
  random **0.194740**, agreement rank **0.204155**. Delta versus random **+0.004189**
  interval **[−0.005810, 0.013785]**; versus agreement **−0.005226**, interval
  **[−0.015983, 0.004889]**. No confirmed learned-quality advantage.
- Explicit temporal ablation, full minus 9-field model at penalty 0/primary cap:
  **+0.006932**, group interval **[−0.002086, 0.015823]**. AUC full/no-temporal
  **0.628222/0.557405**, diagnostic/un-calibrated, not proof of temporal relevance.
  Threshold .5 primary model routes 185, nDCG 0.196306; 25% cap routes 124, nDCG
  0.200393. None replaces the predeclared primary point after looking at results.
- Intervals: 2000 source-group resamples, query-weighted, fixed OOF predictions without
  refitting. No population/held-out-test superiority or multiplicity-corrected claim.
  Full raw decision/fit artifacts remain local; aggregate excludes model weights/text.
- Resources: collection fast mean/p95 **93.563/133.831 ms**; incremental deep
  **1168.680/1640.079 ms**; feature mean **1.830 ms** already in fast. Neural FP32/batch16/
  max512/concurrency1/three warmups unchanged; 50,300 pairs including warmup, zero at cap.
  Fast allocator **460.514/486 MiB**, deep **2728.898/4626 MiB** allocated/reserved.
  No simultaneous residence, host RSS or full-process memory claim.
- CPU primary JSON inference mean/p50/p95 **0.009164/0.008603/0.010073 ms**, warm numeric
  feature objects, no parsing/loading/feature extraction/HTTP. Modeled primary mean with
  router **195.949 ms** versus fast 93.563 / agreement-budget 207.566 / always-deep
  1262.242 ms. Separate stage sums exclude quota sorting and are not measured live p95.
- Fitting: 30 fold fits, zero single-class fallback; saved final primary model fitted on
  all selected 500 train rows, 71 positives, 19 LBFGS iterations. Its training predictions
  are never substituted for OOF evaluation. JSON parameters reproduce sklearn, including
  new missing values and all-empty training columns. Model weights stay ignored locally.
- Replay: exact fold/OOF scores/model states/decisions/quality/intervals, final model and
  plans byte-identical. Timings vary and are retained. Actual serialized fold models
  reproduce every held-out score. Data/router snapshots and analysis hashes verified.
- **157 CPU tests pass**, Ruff lint/format and diff checks pass. New tests include
  held-out label counterfactuals, held-out outlier preprocessing isolation, source guards
  even after rehashing, group overlap, within-fold quotas, clustered intervals, safe JSON
  roundtrip and forbidden outcome/ID model columns. Core tests remain CPU/offline; routing
  tests skip without sklearn. Existing third-party SQLAlchemy deprecation warning only.
- Tracking FINISHED: data fast **f33af6d892db41d098858d92b0c010a0**, deep
  **0498406345ce4eb48db41c563688f4b7**, grouped router
  **a47d56cea741452d82e64501cf051aa0**. Router log is idempotent with eight explicit
  artifacts; analysis aggregate/PNG/SVG/provenance attached separately. Source data run
  manifest preserved. Figure inspected; no raw failure text uploaded.
- Not run: routing validation/test, all-2058-train fit, new neural/model search, real
  routed-service p95/load test, calibrated probabilities or TEMPO/true version chains.
  No commit/push in this task. Next: freeze primary logistic and matched agreement control
  for validation, retaining these inconclusive/negative learned-router results.


### 2026-11-27 — M4 / first train-only utility pilot

- Goal: measure training-fold fast/deep utility before fitting a router, preserving the
  prior validation-only negative results and untouched final test. User authorized the
  next experiments; existing pinned models/data reused with no downloads or paid APIs.
- New files: `evaluation/pilot.py`, `routing/features.py`, `routing/targets.py` and package
  initializer; frozen pilot config, `tests/test_m4_pilot.py`, aggregate/report and explicit
  analysis/plot scripts under `experiments/`. Add one CLI entrypoint; no new dependencies
  or environment-lock changes. README/protocol/roadmap/tracking/ADR-016 updated.
- Predeclared: 100 hash-selected train IDs, seed 1729, top 100, existing hybrid RRF 60,
  E5/Korean model pins, FP32/eager/TF32-off, batch 16/max 512. Penalties
  0/0.01/0.05 nDCG per incremental second; disagreement threshold 0.2; query-budget caps
  0/0.1/0.25/0.5/1. Plan/source/config/full-group identities saved before GPU work.
- Leakage safeguards: strict 15-field inference schema accepts only query/fast scores/
  candidate metadata; excludes outcome/ID columns. Feature file and fast manifest hashes
  checkpointed before deep scoring. Separate outcome construction refuses held-out IDs,
  duplicate/missing joins or changed candidate recall. IDs/groups are join/fold metadata,
  not model features. No fitted or fold-learned feature/model exists yet.
- CPU validation commands:

  ```bash
  uv sync --extra tracking --extra dense --group dev
  uv run --frozen --extra tracking --extra dense ruff format .
  uv run --frozen --extra tracking --extra dense ruff check .
  uv run --frozen --extra tracking --extra dense ruff format --check .
  uv run --frozen --extra tracking --extra dense pytest -q
  ```

- **140 tests pass**, Ruff and diff checks pass. Sixteen added CPU cases cover unknown
  metadata, feature schema leakage, held-out config/target rejection, ID/coverage joins,
  incremental-cost units, group preservation, outcome-independent rule/random choices,
  explicit oracle use, frozen-before-scoring fake integration and tracking allowlist.
  Normal tests require no models/GPU/network. Existing SQLAlchemy deprecation warning.
- GPU commands (same thread/offline prefix for each):

  ```bash
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1 uv run --frozen --extra tracking --extra dense temporalproof-pilot --mlflow --output artifacts/m4/company_policies_train100_v1
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1 uv run --frozen --extra tracking --extra dense temporalproof-pilot --mlflow --output artifacts/m4/company_policies_train100_verified_v1
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1 uv run --frozen --extra tracking --extra dense temporalproof-pilot --output artifacts/m4/company_policies_train100_verified_replay_v1
  uv run --frozen --extra tracking --extra dense python experiments/analyze_m4_pilot.py --run artifacts/m4/company_policies_train100_verified_v1 --replay artifacts/m4/company_policies_train100_verified_replay_v1 --measured-on 2026-11-27 --output experiments/results/m4_company_policies_train100_v1.json
  uv run --frozen --extra tracking --extra dense python experiments/plot_m4_pilot.py --results experiments/results/m4_company_policies_train100_v1.json --output artifacts/m4/analysis/train100_quality_cost.png
  ```

- First attempt stopped after fast evaluation on an overly strict zero-allocation guard;
  no deep scoring/targets occurred. Original directory retained. Corrected guard verifies
  encoder model collection by weak reference, records residual allocator state 9,568,256
  bytes (9.125 MiB), and then loads deep sequentially. Persistent backend workspaces make
  zero allocations an invalid removal criterion; see ADR-016/PyTorch 2.10 reference.
  Aborted fast rankings/scores/qrels/features exactly match the corrected run.
- Quality, 100 selected queries from 100 distinct groups: hybrid nDCG **0.1816883117**,
  Recall@10/20/100 **0.247833 / 0.302333 / 0.386333**; deep nDCG **0.1582155606**,
  recalls **0.207 / 0.233667 / 0.386333**. Mean gain **−0.023473**, conditional paired
  interval **[−0.059726, 0.013150]**, 15 gains/18 regressions/67 unchanged. 45 pools
  have no judged positive; candidate recall identical per query. Targets positive at
  lambdas 0/0.01/0.05: **15/15/13**. No manually supplied labels or changes to qrels.
- Fixed low-agreement rule routes **64**, nDCG **0.187237**, delta **+0.005549** with
  interval **[−0.013982, 0.028870]**, 7 gains/7 regressions. Modeled additive mean
  **843.716 ms**, versus fast 94.503 ms. Year-and-disagreement has identical choices.
  These are in-sample controls, not established predictive/held-out gains.
- Offline outcome-aware upper bound routes 15 positive queries at caps >=25%, nDCG
  **0.217611**, modeled mean 257.871 ms. Clearly non-deployable; no oracle feature is
  exposed. All predeclared random/oracle budgets and slices retained, with no tuning.
- Actual stage timings, initial/replay: fast including features mean **94.503/90.535 ms**,
  p95 **123.161/123.463 ms**; incremental deep mean **1,151.802/1,147.255 ms**, p95
  **1,438.660/1,413.324 ms**. Features mean **1.795/1.751 ms**, already included in fast.
  No feature-free fast timing or combined live/p95 result. Same RTX 5060 Ti/Ryzen host,
  concurrency 1, thread environment 1, three warmups. Embedding cache reused/verified.
- Both replays: fast allocator peaks **459.697/484 MiB** allocated/reserved; deep
  **2,728.898/4,626 MiB**. No full-process VRAM/RSS claim. Deep 10,300 pairs including
  warmup, zero at token limit. Models not concurrently resident; backend state recorded.
- Replay exactness: config/plan/features, fast/deep rankings including all scores and
  qrels byte-identical. Quality/gains/groups/paired deltas match. Cost-label changes at
  every lambda **0**; actual timing variation retained. Distinct fast manifest pins
  reflect measured times, not changed candidates. Both completed source snapshots match
  delivered method code. This is not 200 independent queries.
- Tracking verified: fast **66198b1aee61450a804c7b33e6363776**, deep
  **001ba53181f041c49df1ca9c88ca8b63**, FINISHED with six standard evidence artifacts each.
  Deep stores the explicit pilot allowlist plus checked aggregate/PNG/SVG/provenance in
  `pilot/analysis`; copied pilot hashes verified. Raw failure text stays local.
- Report/aggregate/script hashes and a standalone quality–modeled-cost scientific figure
  are reproducible; figure inspected locally. No benchmark text/targets/weights committed.
- Not run: fitted router, larger train sample, grouped out-of-fold training, new validation/
  final-test evaluation, TEMPO, real routed pipeline p95, API/load tests or total-process
  resources. No commit/push in this task. Next: larger predeclared train sample and grouped
  simple-router baseline, retaining all negative outcomes and train-only safeguards.


### 2026-11-26 — M3 follow-up / pinned Korean alternative

- Goal: check one explicitly Korean-optimized reranker on the identical frozen M2 pool
  after MiniLM's regression. Existing M2/M3 working-tree changes and evidence preserved.
- Authorization: user approved starting the proposed alternative-model check; earlier
  GPU-download authorization remains applicable. Downloaded ~2.29 GB pinned local assets;
  no new dependency, paid API, remote push or training run introduced.
- Model: dragonkue/bge-reranker-v2-m3-ko revision
  `2aca5884ecac490192af9ebd86836d9073d826cd`; author declares Korean optimization and
  Apache-2.0. Complete fine-tuning data undisclosed, so no independent decontamination
  claim. Six asset sizes/hashes and pinned card hash recorded in a model manifest.
- Files: small ModelSpec registry/shared offline loader in `retrieval/reranker.py`;
  model/revision-pair config validation and model-specific default directory in the
  existing reranking CLI; separate Korean model/experiment configs, seven added CPU
  cases in `tests/test_korean_reranker.py`, report/aggregate and documentation updates.
- Commands executed:

  ```bash
  PYTHONPATH=src .venv/bin/python -m temporalproof.retrieval.reranker --model-id dragonkue/bge-reranker-v2-m3-ko --download
  uv run --frozen --extra tracking --extra dense ruff format .
  uv run --frozen --extra tracking --extra dense ruff check .
  uv run --frozen --extra tracking --extra dense pytest -q
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1 uv run --frozen --extra tracking --extra dense temporalproof-rerank --config configs/experiments/m3_korean_company_policies.json --mlflow --output artifacts/m3/korean_company_policies_validation100_v1
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1 uv run --frozen --extra tracking --extra dense temporalproof-rerank --config configs/experiments/m3_korean_company_policies.json --output artifacts/m3/korean_company_policies_validation100_replay_v1
  ```

- Validation: **124 CPU tests pass**, Ruff lint/format and diff checks pass. New tests
  cover supported/unsupported models and revision pairing, unchanged experiment protocol,
  manifest consistency, checks before GPU/network use, model-specific pinned downloads
  and corruption cleanup. No network/model/GPU inference in normal tests. Existing
  third-party MLflow/SQLAlchemy warning remains. Both CLI help commands checked.
- Independent synthetic Korean GPU smoke ranks a Seoul/South-Korea passage above a
  Paris/France passage (raw logits 12.5105 / -6.8893). Loader has no missing, mismatched
  or unexpected weights. This checks operation/direction, not domain quality.
- Comparability: exact original M2 manifest, pool hash, query order, qrels, cutoffs,
  seed 1729, FP32/eager/TF32-off, batch 16, max 512, longest-first, concurrency 1.
  No tokenizer/model mixing: both tokenizers are pinned and differences disclosed.
  Three selected-query warmups; 10,300 pairs including warmup, none at the length limit.
- Quality: nDCG@10 **0.1637214591**, Recall@10 **0.2**, Recall@20 **0.245**,
  Recall@100 **0.415**; candidate coverage unchanged per query, 43 queries with no gold
  in pool. Versus hybrid: paired nDCG **−0.043963**, conditional interval
  **[−0.086258, −0.004264]**, 11 gains/28 regressions/61 unchanged. Versus MiniLM:
  **+0.053740**, interval **[0.024141, 0.084094]**, 21 gains/5 regressions/74 unchanged.
  Conditional development-sample intervals do not model group dependence or establish
  unseen-domain behavior. No significance/generalization claim beyond that scope.
- Error inspection: 2351/2763/2487/2313 regress, 2059/5/1214 improve. Both policy
  scenario/date confusions and closely matching unjudged alternatives appear; no labels
  changed. Report uses ID-level outcomes and paraphrases, not redistributed raw text.
- Resources: initial/replay mean **1,148.100 / 1,148.535 ms**, p95
  **1,500.089 / 1,499.717 ms**; CPU tokenization mean **20.653 / 20.621 ms**,
  synchronized forward/transfers **1,126.857 / 1,127.344 ms**. Same RTX 5060 Ti/Ryzen
  host and thread environment as M3; encoder unloaded. Both peaks **2,676.298 MiB
  allocated / 3,832 MiB reserved** in PyTorch. No combined pipeline/service/total-VRAM claim.
- Replay: byte-identical all 10,000 scores/rankings, qrels and config; matching metrics,
  candidate hashes and paired deltas. Current source matches both new run snapshots.
  Original BM25/M2/MiniLM evidence retained. MLflow **144b746d2199493fba60acfa5c130f05**
  FINISHED with six evidence artifacts verified. Aggregate includes comparisons against
  hybrid and MiniLM and replay telemetry.
- Decision: neither measured reranker becomes the default always-deep path. No further
  model sweep. Next: small predeclared train-only fast/deep utility pilot before learning
  a router. Validation outcomes are not training targets or inference features.
- Not run: train pilot/targets, router learning, final test/TEMPO, CPU-only inference,
  mixed precision/quantization, live full pipeline, simultaneous-model VRAM or load tests.
  No commit or push performed.


### 2026-11-26 — M3 / fixed reranker, negative result and GPU profiling

- Goal: measure a fixed deep ranking path's incremental quality/cost over the original
  M2 hybrid top-100 before adaptive routing. Existing M2 working-tree changes preserved.
- Authorization: prior user GPU-download approval remains applicable; ~493 MB pinned
  reranker assets downloaded. No training, paid API, remote push or test evaluation.
- New files: `retrieval/reranker.py`, `evaluation/reranking.py`, `tests/test_m3.py`, pinned
  model/experiment configs, `docs/m3_reranker_report.md` and aggregate M3 results. Common
  evaluator adds a label-free ID-aware callback and explicit development warmup override;
  CLI entrypoints, README/protocol/roadmap/decision/tracking docs updated.
- Commands executed:

  ```bash
  PYTHONPATH=src .venv/bin/python -m temporalproof.retrieval.reranker --download
  uv sync --extra tracking --extra dense --group dev
  uv run --frozen --extra tracking --extra dense ruff format .
  uv run --frozen --extra tracking --extra dense ruff check .
  uv run --frozen --extra tracking --extra dense pytest -q
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1 uv run --frozen --extra tracking --extra dense temporalproof-rerank --mlflow --output artifacts/m3/company_policies_validation100_v1
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1 uv run --frozen --extra tracking --extra dense temporalproof-rerank --output artifacts/m3/company_policies_validation100_replay_v1
  ```

- Validation: **117 CPU tests pass**, Ruff lint/format and diff checks pass. Tests use
  synthetic CPU data/fake inference; cover frozen-source hashes, ID/rank/score/cutoff
  errors, qrel/config/split drift, deterministic ties, explicit verified downloads and
  duplicate-query-text ID joins with an untouched synthetic test query. Existing
  third-party SQLAlchemy deprecation warning remains.
- Model: cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 revision
  `1427fd652930e4ba29e8149678df786c240d8825`, model card Apache-2.0. Korean is absent from
  documented supervised mMARCO languages; this is transfer evaluation. FP32/eager,
  TF32 off, batch 16, max 512, dynamic padding/longest-first, raw scalar logit/ID ordering.
  Loader has no missing/mismatched learned weights and verifies legacy position buffer.
  Separate Korean smoke ranks the synthetic relevant passage higher; no benchmark claim.
- Frozen source: original verified M2 hybrid manifest
  `fef933fc67bb78de87ff0c5bcfcb4ba7260dcbe83ba0b53e2185b5e83b7d51dc`; input run
  `8df0d79f34035189c5aa385ea57794b18aa10cee8cd2db51a4d13f7f3700d6ab`. All source outputs,
  original split/query selection, 100 candidates/query and qrels verified before scoring.
  Cross-encoder receives only query/passage text. All 10,000 pair scores saved locally.
- Result: nDCG@10 **0.1099817658**, Recall@10 **0.135833**, Recall@20 **0.169167**,
  Recall@100 **0.415**, 43 queries without gold in pool. Paired nDCG delta **−0.097703**,
  conditional interval **[−0.144189, −0.056641]**, 7 gains/33 regressions/60 unchanged.
  No generalization/significance claim beyond the stated conditional development sample.
- Error inspection: IDs 2351/2313/2763 regress; 1868/758/200 improve. Some unjudged
  top hits closely match query scenarios; others confuse policy conditions. No qrels or
  source data changed. No pair reached 512 tokens (10,300 including warmup).
- Initial/replay rerank mean **149.703 / 147.124 ms**, p95 **204.211 / 200.628 ms**;
  CPU tokenization mean **20.179 / 19.811 ms**, synchronized forward/transfers mean
  **129.142 / 126.947 ms**. Concurrency 1, three explicit selected-query warmups excluded
  from latency, thread environment=1 on the same RTX 5060 Ti/Ryzen 5 7500F host.
- Both runs peak **784.868 MiB allocated / 1,540 MiB reserved** in PyTorch's allocator.
  Encoder not loaded concurrently. These are rerank-only stage timings and allocator
  telemetry, not live end-to-end p95, service throughput or total process VRAM/RSS.
- Replay: byte-identical rankings including scores, qrels/config; identical quality,
  candidate pool hashes and paired deltas. Final source snapshot matches run manifests.
  M1/M2 original evidence unchanged. Local MLflow run
  `1419b5ef303b4611a38e40a9f61cdfa9` FINISHED, six evidence artifacts verified; UI health OK.
- Not run: CPU-only inference, alternative reranker, training/router labels, final test,
  TEMPO, live hybrid+reranker pipeline/load tests. No commit/push performed.
- Next gate: retain negative MiniLM baseline and check another explicitly Korean-capable
  reranker on identical candidates before M4. Future router targets must be train-only;
  these validation outcomes must never become router-training labels.

### 2026-11-26 — M2 / GPU dense, hybrid and insertion-time baselines

- Goal: compare lexical/semantic/hybrid retrieval and a documented temporal metadata
  heuristic under the unchanged M1 corpus, split and validation selection.
- Authorization: user explicitly approved GPU model/dependency downloads ("для гпу все").
  No model training, paid APIs, remote tracking or final-test evaluation was used.
- Files changed: `pyproject.toml`, `uv.lock`; common evaluator injection/method metadata;
  `retrieval/encoder.py`, `dense.py`, `fusion.py`, `evaluation/comparison.py`, `tests/test_m2.py`;
  M2 config, model asset manifest, aggregate results and report; README and agent/protocol docs.
- Commands executed:

  ```bash
  uv sync --extra tracking --extra dense --group dev
  PYTHONPATH=src python3 -m temporalproof.retrieval.encoder --download
  uv run --frozen --extra tracking --extra dense ruff format .
  uv run --frozen --extra tracking --extra dense ruff check .
  uv run --frozen --extra tracking --extra dense pytest -q
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1 uv run --frozen --extra tracking --extra dense temporalproof-compare --mlflow --output artifacts/m2/company_policies_validation100_v1
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1 uv run --frozen --extra tracking --extra dense temporalproof-compare --output artifacts/m2/company_policies_validation100_replay_v1
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1 uv run --frozen --extra tracking --extra dense temporalproof-compare --mlflow --output artifacts/m2/company_policies_validation100_verified_v1
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1 uv run --frozen --extra tracking --extra dense temporalproof-compare --output artifacts/m2/company_policies_validation100_verified_replay_v1
  ```

- Validation: **102 CPU tests pass**, Ruff checks pass. Initial syntax/import/line-length
  findings corrected before measurements. New tests cover FAISS tie/ID alignment, bad
  vectors, explicit checked downloads, cache integrity/reuse, rank fusion, missing dates,
  equal/past/future insertion boundaries, candidate parity, paired query joins/regressions
  and the common label-free retrieval callback. Unit tests use no model/GPU inference.
- GPU smoke: two independent Korean strings encoded to finite unit vectors `(2,384)`.
  Model load has no missing/mismatched learned parameters; a legacy position-ID buffer
  was checked against its generated default, without changing original weights.
- Model: intfloat/multilingual-e5-small@614241f622f53c4eeff9890bdc4f31cfecc418b3,
  MIT card, six pinned assets (~493 MB), FP32, eager attention, max 512, batch 16, prefixes
  and masked-mean/L2 pooling. PyTorch 2.10.0 / Transformers 5.5.0 / FAISS CPU 1.16.0.
- Hardware: RTX 5060 Ti 16 GB, CUDA 12.8; CPU Ryzen 5 7500F / WSL2 / Python 3.13.11.
  Sequential concurrency 1, thread environment=1; query GPU work is synchronized.
- Scope: all 30,000 original passages, original 100 validation IDs/split SHA unchanged;
  top 100 per method, fixed RRF offset 60 and insertion bonus 0.1. The temporal variant
  is a symmetric insertion-gap diagnostic, not event-time/validity inference or filtering.
- Quality: BM25 nDCG@10 0.1759587703 / dense 0.1500424340 / hybrid 0.2076845949 /
  insertion 0.2036611501. Recall@100 respectively 0.393333 / 0.361667 / 0.415 / 0.415.
  Hybrid's paired nDCG delta +0.031726 has conditional interval [-0.008300, 0.071907];
  24 queries improve, 17 regress. Insertion versus hybrid delta -0.004023: 7 improve,
  9 regress, 84 unchanged. No significance/generalization claim is made.
- Initial/replay rankings including scores, qrels, copied configs and quality summaries
  match exactly. M1 BM25 quality and selected IDs match exactly. Temporal/hybrid candidate
  sets match for every query. Full texts/qrels remain ignored locally; unchanged ID-level
  judgments can penalize useful unjudged text, as shown by case 1214.
- Evidence: `docs/m2_retrieval_report.md` and aggregate results include source manifests,
  conditional intervals, resources, replay scope and positive/negative examples. A final
  cache hardening adds the environment lock hash so dependency changes cannot silently
  reuse embeddings. Final verification/replay also produced byte-identical rankings,
  scores, qrels/configs and metrics; their source snapshot and environment lock match the
  delivered implementation. Earlier check runs are retained, not hidden or pooled as
  additional independent queries.
- Final resources: embedding/cache build 34.076 s; FAISS build 93.680 ms; peak PyTorch
  allocator 923.195 MiB allocated / 1,518 MiB reserved, not total-process VRAM. Sequential
  mean times BM25/dense/hybrid/insertion: 77.755 / 11.913 / 88.590 / 90.572 ms; replay
  variation and exact scope are in the report. No host peak RSS or service throughput claim.
- Final MLflow run IDs: BM25 `7f78491db25643d09fde0f681a17b125`, dense
  `f66fcec374824e9095c600cfa229d9e6`, hybrid `ffb70dac7f2a4977acc4074d5a82cf16`,
  insertion `bcaae473e89d401587302b2e9800a626`.
- Not run: final test, domain/TEMPO transfer, full official TimelyRAG reproduction,
  neural reranker/router, service load tests or total-process peak VRAM/RSS.
- Next: freeze a candidate pool and measure a compact fixed multilingual reranker's
  incremental quality/time before generating training-fold router labels.

### 2026-11-26 — Local MLflow setup

- Goal: provide local experiment persistence/UI and integrate existing BM25 output after
  the user chose local hosting. No remote tracking service, model or GPU job introduced.
- Files changed: optional dependency/CLI in `pyproject.toml`, `uv.lock`, `.gitignore`,
  `src/temporalproof/tracking/`, BM25 CLI flag, `tests/test_tracking.py`, `docs/mlflow.md`,
  README, architecture decisions and this handoff; M1 report updated to link tracking.
- Commands executed:

  ```bash
  uv sync --extra tracking --group dev
  uv run --frozen --extra tracking ruff format .
  uv run --frozen --extra tracking ruff check .
  uv run --frozen --extra tracking pytest -q
  uv run --frozen --extra tracking temporalproof-mlflow import-run --run-dir artifacts/bm25/company_policies_validation100_v1 --measured-on 2026-11-26
  uv run --frozen --extra tracking temporalproof-mlflow server
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen --extra tracking temporalproof-bm25 --mlflow --config artifacts/configs/bm25_mlflow_train_smoke_v1.json --output artifacts/bm25/mlflow_train_smoke_v1
  ```

- Validation: **89 tests passed**, Ruff checks passed. Initial unused-import/line-length
  findings corrected. One third-party SQLAlchemy deprecation warning remains; server
  startup also reports a third-party Starlette deprecation warning. Functional checks pass.
- Tests use tiny independent fixtures and temporary SQLite stores; no benchmark download,
  model inference or UI server is required. Missing tracking extra and failed tracking
  preserve core usability/file results. Normal base-environment sync was not rerun while
  the live server is using its installed optional dependencies.
- Live checks: HTTP root and `/health` return 200; HTTP run listing sees two FINISHED
  records; each has six evidence artifacts. `/get-artifact` serves the original M1
  summary successfully. SDK telemetry client is disabled; wrapper disables UI telemetry.
- Existing M1 import ID: `2bc4266fc7564093a8915c585d1155fd`; source commit/dirty-state,
  source snapshot and metric 0.17595877026340895 retained. Reimport does not duplicate.
- New CLI integration smoke ID: `3438643655224623a76a0247c9c70b21`, three train queries
  over the full corpus. This is a functionality check, not a comparable benchmark score.
- State: ignored `artifacts/mlflow/mlflow.db` and local file artifacts. The UI is started
  at `http://127.0.0.1:5000`; restart the documented command after WSL/session shutdown.
  No autostart service or remote access was configured. No commits/pushes in this task.
- Next: M2 dense/hybrid comparisons can use the established local tracking setup while
  retaining immutable file output, the original split and fixed validation selection.

### 2026-11-26 — M1 / frozen split and CPU BM25 baseline

- Goal: establish a deterministic, query-grouped sparse retrieval baseline and first
  failure analysis without changing official data/labels or evaluating final test queries.
- Files changed: `pyproject.toml`, `uv.lock`, archive loader in `data/source.py`, new
  `data/splits.py`, `retrieval/bm25.py`, `evaluation/baseline.py`, reference-prefix metric
  diagnostic, three new test modules, `configs/experiments/bm25_company_policies.json`,
  `data/splits/company_policies_v1.json`, aggregate `experiments/results/` JSON,
  `docs/m1_bm25_report.md`, README and relevant protocol/card/roadmap/decision/status docs.
- Exact commands executed:

  ```bash
  uv sync --group dev
  uv run --frozen ruff format .
  uv run --frozen ruff check .
  uv run --frozen pytest -q
  uv run --frozen ruff format --check .
  uv run --frozen temporalproof-prepare-split
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen temporalproof-bm25 --output artifacts/bm25/company_policies_validation100_v1
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen temporalproof-bm25 --output artifacts/bm25/company_policies_validation100_replay_v1
  cmp artifacts/bm25/company_policies_validation100_v1/run.trec artifacts/bm25/company_policies_validation100_replay_v1/run.trec
  cmp artifacts/bm25/company_policies_validation100_v1/qrels.tsv artifacts/bm25/company_policies_validation100_replay_v1/qrels.tsv
  cmp artifacts/bm25/company_policies_validation100_v1/config.json artifacts/bm25/company_policies_validation100_replay_v1/config.json
  uv sync --frozen --group dev
  git diff --check
  ```

- Validation: **81 tests pass**; lint and format checks pass. Initial lint checks found
  an unused import and overlong lines, corrected before benchmark execution. Existing
  M0 tests still pass. Split regeneration succeeds without changing the frozen file.
- Replay validation: a Python comparison of `run.trec`, `qrels.tsv`, copied config and
  quality summaries found exact equality. Timing differences are retained, not hidden.
  A final checksum check matched generated files, aggregate results, the frozen split
  and the current implementation snapshot to the recorded run manifest.
- Split audit: 2,891 connected groups, largest 20; 2,058 train / 495 validation / 447 test
  query records. Query/template/near-query and exact shared-passage links use no qrels.
  Frozen split SHA-256: `4aab958538041f019363a8ffcc5c5d15d030ebe408d869c17063bf9c3c566fa7`.
  True semantic families/near-duplicate passages are not exhaustively audited.
- Scope: seed 1729; 100 hash-selected validation queries spanning 98 groups; top 100
  candidates from all 30,000 original passages; raw whitespace tokenization; no temporal
  filtering, text deduplication, neural models, tuning or final-test evaluation.
- Quality: qrel-based nDCG@10 0.1759587703; Recall@10 0.23; Recall@20 0.2816666667;
  Recall@100 0.3933333333. Separately named reference prefix-nDCG diagnostic 0.2427621397.
  Conditional query-bootstrap intervals and limits are in the report/results JSON.
- Failure observations: 88/100 queries lack complete gold in top 10; 45/100 have no
  gold in top 100. Fixed worst-five inspection found scenario/cohort/date confusions;
  these are observations, not relabeled temporal gold. Full text stays ignored locally.
- Timing scope: sequential warm CPU queries on AMD Ryzen 5 7500F, 12 visible logical CPUs,
  WSL2, Python 3.13.11, thread env variables=1. Initial mean/p50/p95: 70.205/70.288/101.995
  ms; replay: 69.003/69.707/97.380 ms. Not API/load-test timing. GPU and peak memory unmeasured.
- Provenance: pinned TimelyRAG revision/checksum unchanged; Git parent `ff7322d` with dirty
  working tree and exact implementation/dependency hashes recorded in run manifests.
- Not run: final test, dense/hybrid, neural reranker/router, MLflow, model downloads,
  GPU or load tests. No commits/pushes performed as part of M1.
- Next task: M2 dense/hybrid candidate comparison, with unchanged split/selection and
  per-query analysis; retain untouched test and existing temporal/license caveats.

### 2026-11-26 — M0 / Company Policies audit foundation

- Goal: turn the initial repository/dataset inspection into a repeatable, CPU-only audit.
- Files changed: `pyproject.toml`, `uv.lock`, `.gitignore`, package files under
  `src/temporalproof/data/` and `src/temporalproof/evaluation/`, three test modules and
  `tests/fixtures/timelyqa_synthetic.jsonl`, `configs/datasets/timelyqa_company_policies.json`,
  `docs/dataset_card.md`, `docs/benchmark_protocol.md`, README and agent handoff/protocol/roadmap/decisions.
- Source revision: `kaist-dmlab/TimelyRAG@5213a0c1743f23fd52a258005c3887aaf7e8cd0f`.
  Archive SHA-256: `a006481ffdf723d4b15554da2c621ebdfefd59b78ad37c58a633b3b71de247ad`.
- Setup command executed: `uv sync --group dev`.
- Frozen setup rechecked successfully: `uv sync --frozen --group dev`.
- Validation commands executed:

  ```bash
  uv run --frozen ruff format .
  uv run --frozen ruff check .
  uv run --frozen pytest -q
  uv run --frozen ruff format --check .
  /usr/bin/time -v uv run --frozen temporalproof-audit --sample-size 50
  uv run --frozen temporalproof-audit --download --archive data/raw/download_smoke/datasets.zip --output artifacts/audits/download_smoke.json
  uv run --frozen temporalproof-audit --output artifacts/audits/repeat.json
  cmp artifacts/audits/company_policies.json artifacts/audits/repeat.json
  cmp artifacts/audits/company_policies.json artifacts/audits/download_smoke.json
  git check-ignore data/raw/timelyqa/5213a0c1743f23fd52a258005c3887aaf7e8cd0f/datasets.zip
  git diff --check
  ```

- Results: **61 tests passed**; Ruff lint/format checks passed. Fresh opt-in download,
  cached offline audit and repeated audit succeeded; JSON reports were byte-identical.
  Full audit counted 3,000 queries / 30,000 unique document IDs. The first 50 records
  (500 documents) provide a deterministic schema sample.
- Audit observations: 2,976 distinct query texts, 27,199 distinct document texts;
  no local/global gold mapping disagreements; 7,533 binary positive judgments;
  one empty answer; ten optional document titles; no explicit event-time fields;
  47 unparseable document insertion strings; 1,253 later-inserted positives across
  911 queries (all positives are later-inserted in 146 queries).
- Early checks that failed, now resolved: unknown JSON keys appeared in error locations;
  sanitizer now redacts them and its regression test passes. Initial strict timestamp
  validation and nonempty-answer assumptions stopped the real audit; the adapter now
  preserves malformed timestamp strings, reports unknown parsed times, and accepts the
  observed empty answer without discarding qrels. Initial Ruff line-length findings and
  the final diff's README trailing-whitespace finding fixed.
- Research decisions: ADR-007 preserves raw time uncertainty; ADR-008 separates qrel-based
  metrics from reference reproduction. Reference source files remain unchanged.
- Not run: BM25, any model download/training, final train/test evaluation, GPU checks,
  API/load tests, Python 3.11 execution or clean-machine setup.

## Open questions / constraints

1. **License:** inspected pinned repository/archive contain no explicit license file;
   GitHub license metadata was null. The paper describes a permissive research release
   without specifying precise terms in the inspected statement. Do not redistribute
   benchmark text/reference code on the basis of the project's MIT license.
2. **Temporal evaluation:** insertion time is not valid time. No event-time/validity labels
   are supplied. Strict known-at filtering conflicts with later-inserted positives;
   keep original labels intact and define any temporal slice separately.
3. **Splits:** M1 supplies a custom frozen grouping/split; it is not an author-provided
   split. Query templates/near queries and exact shared passages are grouped, but residual
   semantic-family and near-passage leakage risk remains. Full unlabeled corpus is shared;
   this is query-held-out evaluation, not corpus/domain/temporal separation.
4. **Official comparison:** reference nDCG normalizes over retrieved positives; reference
   best-alpha uses query qrels. Neither can silently replace the main qrel-based protocol.
5. **Models / transfer:** one Korean-capable E5 baseline is measured locally; cross-domain
   transfer and full-process resource measurements remain unverified. A compact multilingual
   MiniLM reranker regresses on Korean transfer. A separately pinned Korean BGE follow-up
   is now measured and also regresses versus hybrid; neither is adopted as default deep
   path. Its complete fine-tuning corpus is undisclosed; decontamination is not established.
   A pinned TEMPO Iota adapter and10-query frozen-method GPU smoke are now measured
   (M4.27), with zero gate coverage. Broad transfer and any judge API remain unimplemented.

## Recommended next task

FC is complete; never rerun its test447. Integrate verified FC numbers/verdicts into
thesis/defense materials using the generated draft, preserving historical exposure,
correction scope and the inconclusive family-VAR result. Do not infer direct global-
versus-VAR significance or learned-router advantage from FC. Web build/testing is the
next separately scoped product increment; no new model training is required by this
completion note.
