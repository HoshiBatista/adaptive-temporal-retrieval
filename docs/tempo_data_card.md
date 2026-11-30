# TEMPO data card — pinned Iota audit, M4.27

Observed 2026-11-30. Sources are the TEMPO team's
[code snapshot](https://github.com/tempo-bench/Tempo/tree/8731487254e0988eaf2ca4ae3e93ff587fec64d0)
and [dataset snapshot](https://huggingface.co/datasets/tempo26/Tempo/tree/1dba7027d0afa628993c6dd794e9b68c657a6fac).
The dataset card declares **CC-BY-4.0**. The inspected code tree has no license
file; the downloaded code is inspected locally, not redistributed or imported.
Attribution remains to the TEMPO/tempo26 release and underlying cited sources.
This audit does not settle every underlying document's rights. Raw content and
reference code stay in ignored `data/raw/tempo/`.

## Availability and selection

Both public endpoints were accessible without credentials. The pinned HF
revision has documents/examples/steps configurations and domain-named splits.
These names are **domains**, not official train/validation/test partitions.
Reasoning-augmented configurations are separate releases of rewritten inputs;
none is used here. Iota was selected by minimum compressed corpus-file size,
before retrieval quality was computed. Its corpus is26,436,025 bytes; all
10 pinned input/reference files total26,670,216 bytes. No large models or
paid judge calls were required. Other domains were not downloaded/evaluated.

[Source URLs, sizes and checksums](../experiments/configs/m4_tempo_iota_sources_v1.json)
allow bounded, checksum-verified reproduction. Corpus-file sizes for all13
domains are retained in that metadata manifest to explain the selection.

## Actual records inspected

| Configuration | Iota records | Observed fields |
| --- | ---: | --- |
| documents | 10,372 | id, content |
| examples | 10 | id, query, gold_ids, gold_answers, negative_ids |
| steps | 10 parent rows | id, query, gold_ids, gold_answers, query_guidance, gold_passage_annotations |

All10 main queries and the first40 lexical-ID document prefixes/fields were
inspected. Queries contain English text and HTML; documents contain English
passages, including distractors from other subject matter. Raw HTML/text are
preserved in the transfer run. Main query IDs and document IDs are unique.
No exact normalized query duplicates were found; near-duplicate/family overlap
across all domains has not been audited. No inference-time query-guidance
or gold-passage annotation is used.

Main relevance is binary membership in published gold_ids, with2–6 positives
per query (38 total). All main positives and non-sentinel exclusion IDs exist
in the corpus; positive/exclusion sets are disjoint. The negative_ids counts
per query are164,0,49,84,39,20,223,227,0,772. Unknown/unjudged documents are
not established irrelevant. Gold answers are not retrieval features.

The10 steps rows share the main query IDs and parent gold sets. Their
query_guidance contains32 nested retrieval-plan steps, each with step-level
gold_ids. All nested positive IDs resolve to corpus documents. Thus rows
cannot be counted as32 independent main queries. Step-level retrieval and
judge-based temporal evaluation are not executed in M4.27.

## Time semantics and transfer boundary

The document schema exposes no native event/valid, publication or ingestion
time fields. Textual dates do not establish applicability. The existing
Company Policies explicit Korean policy-day extractor selects **0/10** query
targets and **0/10,372** document rule-start dates. This is absence of coverage
for that specific extractor, not evidence that TEMPO has no temporal meaning.
Many inspected questions concern process/confirmation timing rather than a
single explicit policy-effective day. No translation, heuristic fallback or
English parser is silently substituted for the frozen method.

## Official evaluation inspected

Pinned run.py loads domain queries/documents, constructs binary qrels and
passes results to calculate_retrieval_metrics in retrievers.py. Standard
metrics use pytrec_eval, including nDCG/recall; these can conceptually be
calculated without an LLM. The code removes each query's negative_ids before
ranking/truncation. The dataset card explicitly distinguishes this masked
paper protocol from stricter full-corpus evaluation.

M4.27 primary ranking retains all documents and never consumes negative_ids.
An offline BM25 mask diagnostic applies the released exclusions only after
primary predictions are saved. It is not a deployable inference feature.
The official BM25 uses a Lucene analyzer/gensim LuceneBM25Model, k1=0.9,b=0.4;
our frozen local baseline uses rank_bm25 whitespace tokenization,k1=1.5,b=0.75.
Our pinned multilingual-e5-small also differs from the official E5 model path.
Tie-breaking and truncation are recorded in the report. No leaderboard
reproduction or direct score comparison is claimed. The unmodified official
evaluator was inspected but not executed; no pytrec_eval parity run occurred.

The separate temporal_metrics.py performs LLM judgments. Its provider/model/
prompt-specific temporal metrics are not local qrel-based nDCG, and no judge
has been invoked. Do not populate temporal-coverage/precision results from
our parser coverage counts. Future broad transfer requires a declared domain
protocol and separate development data for any changed parser/routing rule.
