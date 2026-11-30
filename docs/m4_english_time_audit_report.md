# M4.28 — English temporal-cue diagnostic on observed Iota

English lexical cues occur in **10/10 Iota questions**, but a complete calendar
day occurs in **1/10**, a yearless day in **1/10**, and policy-context/day
co-occurrences in **0/10**. This separates lexical temporal coverage from the
specific policy-day task required by the frozen Company Policies gate.
The new module selects no target time, infers no applicability, and changes
no routing or ranking. There is no new quality or speed result.

Law is reserved for a subsequent domain check at the same pinned dataset
revision, before its query/annotation/outcome access. Its compressed corpus
size is53,362,078 bytes. No Law file is downloaded or opened in this stage.
This reservation is a candidate domain holdout; query/family and shared-corpus
overlap must still be audited before an independence claim.

## Protocol and provenance

[Configuration](../experiments/configs/m4_english_time_audit_v1.json), SHA256
`6441e160bd35e94349ced3d62311b830525dc2acbceed083c2448b93a715cb69`, fixes
Iota as observed development data, Law as reserved, cue/date families,
HTML policy and the annotation-only audit boundary. Iota text, published
annotations and retrieval outcomes were already observed. This is a
retrospective diagnostic, not new independent confirmation.

Before coverage calculation, the runner saves the plan and hashes the feature
implementation. It verifies Iota input pins and original M4.27 source/candidate
hashes. The frozen Korean control modules pass their existing checksums.
Text-only document/query features are saved before joining published
query_guidance for descriptive counts. The extraction function accepts text
only; neither guidance, gold IDs, answers, negative IDs nor model outcomes are
inputs. Cached hybrid candidates are allowed pre-deep evidence; the audit
reads only their hybrid IDs, not realized reranker scores or retrieval quality.

The normalizer reads visible HTML text and ignores attributes, script and style
content; it then uses NFKC/whitespace normalization. Dates in link URLs cannot
supply a missing year. Calendar diagnostics recognize ISO YYYY-MM-DD, named
English month/day with optional year, bare1900–2099 year mentions, and ambiguous
numeric day/month/year strings. Impossible dates stay invalid, yearless dates
stay yearless and numeric locale ambiguity stays unknown. No target datetime
or timezone is assigned. Datetime text may contain a day component without
establishing the query's intended retrieval target.

Lexical families are duration, process/clock timing, rate/trend and relative
reference. Complete days near policy words are counted only as co-occurrences
in the same sentence within120 characters on each side. Planning, negation,
physical-law usage and date role are not validated. Do not plug this count
into the old start-date feature and claim equivalent semantics.

## Observed coverage

| Diagnostic | Questions with feature | Documents with feature |
| --- | ---: | ---: |
| Any lexical/calendar cue | 10/10 | 7599/10372 |
| Complete calendar day | 1/10 | 569/10372 |
| Yearless named day | 1/10 | 181/10372 |
| Standalone year mention | 0/10 | 2186/10372 |
| Ambiguous numeric date | 0/10 | 121/10372 |
| Invalid calendar mention | 0/10 | 3/10372 |
| Complete day near policy word | 0/10 | 40/10372 |

Families overlap. Query-family counts are duration5, process timing6,
rate/trend3 and relative reference7. There are2279 complete-day mentions
across569 documents and64 policy-context co-occurrences across40 documents;
none establishes an effective/valid start. The existing Korean query-target
and document-start coverage remains the M4.27 zero-coverage control.

In cached hybrid top100, all10 queries have at least one document with a
complete calendar day, and7 have a document with a policy-context/day
co-occurrence. That is candidate feature availability, not relevant temporal
evidence, applicability, or a reason to route without validation. Gold IDs
are not used to calculate these availability counts.

The complete query date belongs to ID2194_800's example timestamp for a
node clock. It is not identified as a policy-effective target. ID2714_798
contains a yearless April day; the extractor does not infer the year from
an external URL or current date. These cases explain why generic date
recognition alone is insufficient for the old gate's target contract.

## Published annotations are descriptive

The source has10 published is_temporal_query=True rows: duration1,
ongoing_status5, timeline2 and when2. Granularities include duration, process
timing, timestamp, range, date and broader periods. Cross-tabs by these
annotations are in the aggregate. Our lexical families are not their ontology.
No accuracy, precision, recall, calibration or validity score is estimated;
all-positive, ten-query development data cannot establish a general classifier.
The observation motivates separately evaluated intent features, not automatic
translation of a policy-day gate into a duration/process reasoning solution.

## Verification and reproduction

Two runs match byte-for-byte in plan, all document features, all query features
and summary. All **357 source-enabled tests passed**. New tests cover HTML/URL
and hidden-text exclusion, valid/invalid leap/calendar dates, yearless/ambiguous
mentions, avoiding year fallback from invalid dates, word boundaries, sentence
context and the text-only input signature. Ruff/format/diff checks pass; the
existing SQLAlchemy deprecation warning remains.

This CPU-only diagnostic reuses GPU-generated candidate IDs. It makes no new
model call, download, judge/API request or model fit. Local MLflow run
`50d19032f00245828f1e5dc402cd16dc` is FINISHED and stores only the aggregate;
raw text and per-record features stay local/ignored.
[Aggregate](../experiments/results/m4_english_time_audit_iota_v1.json)

```bash
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.english_time_audit --output artifacts/m4/english_time_audit_iota_v1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.english_time_audit --output artifacts/m4/english_time_audit_iota_replay_v1
uv run --frozen --extra tracking --extra dense --extra routing python experiments/export_english_time_audit.py --run artifacts/m4/english_time_audit_iota_v1 --replay artifacts/m4/english_time_audit_iota_replay_v1 --output experiments/results/m4_english_time_audit_iota_v1.json --mlflow
TEMPORALPROOF_REFERENCE_TESTS=1 uv run --frozen --extra tracking --extra dense --extra routing pytest -q
uv run --frozen --extra tracking --extra dense --extra routing ruff check .
uv run --frozen --extra tracking --extra dense --extra routing ruff format --check .
git diff --check
```

Use fresh outputs and the pinned M4.27 local inputs/candidates. Next freeze the
Law feature-coverage and overlap-audit protocol before opening that domain,
then test this exact cue extractor without adapting it to Law annotations.
A future routing intervention needs its own predeclared quality/cost comparison.
Company Policies test and Iota outcomes stay observed; no new temporal ranking
or adaptive expensive-reranker advantage is established.
