# T1 — Frozen cross-domain transfer protocol

**Frozen 2026-11-30, before any model, ranking or metric was run on the transfer domains,
and before R3/R4 full results were known.** Its purpose is the strongest available test of
generalization. Every model and policy is fitted on Company Policies train data only. They
are then evaluated, unchanged, on three TimelyRAG domains that no prior step used. The T0
audit found no material lexical overlap with the development domain (see the
[data card](transfer_data_card.md)).

Config: [`configs/experiments/t1_transfer.json`](../configs/experiments/t1_transfer.json).

## Frozen artifacts (no adaptation of any kind)

- **Lexical:** Kiwi BM25, `kiwi_content_morphemes_number_unit_v1` with k1 1.5 / b 0.75 /
  ε 0.25, the R2a policy.
- **Dense:**
  - pinned E5-small zero-shot;
  - the selected R2b checkpoint, `artifacts/r2b/full_v3`, epoch 3, whose SHA-256 is
    checked against the R2b summary.
- **Fast path:** RRF(60) of Kiwi top300 and fine-tuned dense top300, as in R2b.
- **Deep path:** the selected R3 checkpoint (`artifacts/r3/full_v1`, SHA-256 from its
  summary) reranks the fast top100, as in R3. The zero-shot cross-encoder serves as a
  control.
- **Router:** the R4 logistic router and its b = 0.25 threshold, both fitted and fixed on
  Company internal dev (`artifacts/r4/full_v1`). Transfer domains get no refitting and no
  threshold recalibration.
- The artifacts are used whatever R3/R4 show on validation. If R3 or R4 fails on
  validation, its transfer result is still reported.

## Data roles

Each domain is evaluated separately on its own 30,000-passage corpus, the union of its
`docs_ko`. All 3,000 queries are used. None of them was used for fitting, selection or
thresholds. IDs are domain-scoped. Law drops the documented 10 `doc_id` fields. Published
binary positives are the qrels. Bootstrap units are query groups from `splits.build_groups`
(the Company split policy) applied within each domain. This matters for Terms of Service,
with its 150 repeated-query groups.

## Arms

Kiwi BM25; E5 zero-shot dense and hybrid; E5 fine-tuned dense and hybrid (fast); fine-tuned
CE rerank (deep). The zero-shot CE rerank runs on a 500-query SHA-256-selected sample per
domain, seed 1729, as a control. The learned router at b = 0.25, random routing at the
router's achieved fraction (exact expectation), and the record-local version-selection
pool (R1 style) for fast versus deep complete the set.

## Pre-registered contrasts (nDCG@10, per domain)

| Family | Contrast | Question |
|---|---|---|
| P1 | fine-tuned hybrid − zero-shot hybrid | Does in-domain dense fine-tuning transfer? |
| P2 | fine-tuned CE rerank − fine-tuned hybrid | Does the deep path transfer? |
| P3 | learned router (b = 0.25) − random at the same fraction | Does the routing signal transfer? |

Each family covers three domains. A family-wise result counts as **positive for a domain**
only when its Bonferroni-adjusted interval excludes zero: a percentile interval at
1 − 0.05/3 ≈ 98.33%, from a paired group bootstrap with 2,000 draws and seed 1729.
Unadjusted 95% intervals, Recall@10/100, gains/regressions and per-category means are
reported as secondary. A domain is never dropped after its results are seen.

## Cost

Measured on the same Apple MPS machine as R2b/R3: index/encoding time per domain and
per-query deep rerank latency (mean/p50/p95). These are development-machine numbers.

## Stopping and reporting rules

- One run per domain. A crash may be rerun after a code fix that does not touch metrics,
  ranking or models, and the fix is reported.
- No model, threshold, depth, tokenizer or fusion change after any transfer metric has
  been observed.
- Company Policies test447 stays untouched. Its final evaluation is a separate frozen step.
