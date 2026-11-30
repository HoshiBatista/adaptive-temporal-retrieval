# TimelyRAG transfer domains — T0 metadata audit

Audited 2026-11-30. These are integrity and overlap observations only. **No retrieval model,
ranking or metric was run on these domains** before the transfer protocol was frozen.

## Source

The domains come from the same pinned archive as Company Policies: TimelyRAG revision
`5213a0c1…`, archive SHA-256 `a006481f…247ad`. The three other domain members are:

| Domain | Member | Bytes |
|---|---|---:|
| University | `timelyrag_university_dataset_v2.jsonl` | 12,914,583 |
| Terms of Service | `timelyrag_terms_of_service_dataset_v2.jsonl` | 19,304,083 |
| Law | `timelyrag_law_dataset_v2.jsonl` | 13,328,328 |

The license situation is the same as for Company Policies (see the [M0 card](dataset_card.md)):
no license file at the pinned revision. No benchmark text is committed. The report holds
counts, hashes and ranges only.

## Schema and adapter

All three domains have the Company Policies record schema: 3,000 records with exactly
`index, category, query_ko, answer, query_insert_time, docs_ko, gold_docs_final,
gold_docs_final_global`, and ten passages per record. University and Terms of Service pass
the strict typed adapter unchanged. A few passages carry the optional `title` (30 and 20).

**Law:** 10 of its 30,000 passages carry an extra string field `doc_id`, which the strict
adapter rejects. `data/domains.py` removes exactly this field for Law before validation and
counts the removals (10). `global_doc_id` remains the passage key. No other field is changed.

`global_doc_id` values span 10000–39999 in **every** domain. IDs are domain-scoped, so each
domain is evaluated with its own corpus and is never pooled.

## Integrity summary

| | University | Terms of Service | Law |
|---|---:|---:|---:|
| Records / passages | 3,000 / 30,000 | 3,000 / 30,000 | 3,000 / 30,000 |
| Positive judgments | 5,007 | 5,014 | 4,456 |
| Positives per query: 1 / 2 / 3 / ≥4 | 1,399 / 1,207 / 383 / 11 | 1,194 / 1,605 / 194 / 7 | 1,757 / 1,051 / 172 / 20 |
| Repeated exact-query groups (extra occurrences) | 5 (15) | **150 (337)** | 8 (11) |
| Repeated exact-passage groups (extra occurrences) | 2,098 (2,496) | 3,020 (5,392) | 1,997 (2,542) |
| Passage length, median / max characters | 106 / 1,080 | **185 / 2,038** | 109 / 586 |
| Malformed query / passage insertion times | 0 / 22 | 1 / 58 | 1 / 107 |
| Positives inserted after the query (queries; all positives later) | 438 (358; 169) | 185 (160; 68) | 231 (209; 127) |
| Queries containing Hangul | 99.97% | 100% | 100% |
| Category strings | 13 | 9 | 7 |

Categories mostly follow Company Policies' six-type taxonomy, with a few spelling or
language variants (for example a Japanese/Chinese string in Terms of Service). Law splits
"Historical" (181) from "Historical, retrospective fact" (304).

Terms of Service differs most from the development domain. Its passages are longer, so more
inputs will be truncated at 512 encoder tokens and 384 pair tokens. It also has many
repeated queries, which the bootstrap must group.

## Overlap with the development domain

| | University | Terms of Service | Law |
|---|---:|---:|---:|
| Passages with exact normalized text in Company Policies | 0 | 1 | 0 |
| Queries with exact normalized text in Company Policies | 0 | 0 | 0 |
| Sampled passages (200): max char-trigram Jaccard to any Company passage, median | 0.122 | 0.170 | 0.110 |
| … of which ≥ 0.5 / 0.7 / 0.9 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Sampled queries (200): max Jaccard to any Company query, median | 0.125 | 0.216 | 0.164 |
| … of which ≥ 0.5 | 0 | 0 | 0 |

The three transfer domains share no exact passage text with one another.
**Conclusion:** no material lexical overlap with Company Policies was found. A transfer
result therefore measures generalization to new policy domains, not memorized passages.
The near-duplicate check is a 200-item deterministic sample per domain, not an exhaustive
search. Shared generation style (the same LLM pipeline produced all domains) remains a
possible similarity that lexical overlap does not capture.

## Reproduction

```bash
uv run --frozen python -m temporalproof.evaluation.transfer_audit \
  --output artifacts/transfer/t0_audit_v2.json
```

Two runs (before and after a loader refactor) produced identical domain and pairwise
sections. Each run took about 95 s of CPU. The summary is committed as
[`experiments/results/t0_transfer_audit_v1.json`](../experiments/results/t0_transfer_audit_v1.json).
