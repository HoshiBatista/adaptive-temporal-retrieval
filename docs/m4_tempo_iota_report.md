# M4.27 — TEMPO Iota audit and frozen-method GPU transfer smoke

The independent-domain smoke runs over10 queries and all10,372 Iota documents.
Hybrid nDCG@10 is **0.342427**; the frozen gate is identical because it routes
**0/10** queries. The Korean policy-day features have zero query/document
coverage here. This reveals a transfer limitation; it does not establish an
adaptive or temporal quality advantage. No method is fitted or changed.

Dataset/code schemas, availability, licensing and evaluation differences are
recorded in the [TEMPO data card](tempo_data_card.md). The small domain was
selected by compressed size, not retrieval outcomes. Company Policies test
was neither rescored nor used for new fitting. Iota's outcomes are now observed;
any future method selection using them makes Iota development data.

## Fixed collection

The same M4.25 model/parsers/feature source pins and M4.20 model-state checksum
are checked before inference. English text/HTML are passed through unchanged.
Original string document IDs are mapped to integer IDs in lexical order,
which makes score ties use lexical original ID order. Full-corpus BM25 uses
existing whitespace BM25Okapi parameters. Dense retrieval uses the pinned
multilingual-e5-small FP32 model on RTX5060Ti, batch16, max length512, with
an immutable hash-verified corpus-embedding cache and exact FAISS cosine search.
Hybrid fuses BM25/dense top100 with RRF offset60 and returns100 candidates.

Always-temporal and gated-temporal rank exactly that hybrid pool using the
six-feature frozen linear scorer. No expensive cross-encoder is introduced.
Document/query dates remain unknown when the frozen extractor abstains.
Raw published gold answers, query_guidance and passage annotations never
enter features or route decisions. Primary corpus candidates retain every
negative_ids document. All predictions are saved before quality calculation.

## Local full-corpus results

| Method | nDCG@10 | Recall@10 | Recall@20 | Recall@100 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.163208 | 0.166667 | 0.233333 | 0.373333 |
| Dense | 0.293726 | 0.291667 | 0.383333 | 0.556667 |
| Hybrid | 0.342427 | 0.375000 | 0.408333 | 0.473333 |
| Always frozen temporal | 0.330918 | 0.341667 | 0.408333 | 0.473333 |
| Fixed gate | 0.342427 | 0.375000 | 0.408333 | 0.473333 |

These are descriptive10-query smoke means, not full TEMPO benchmark results
or established baseline superiority. Dense Recall100 exceeds hybrid's here;
reranking cannot repair hybrid's missing candidate positives. Always-model
nDCG point delta versus hybrid is−0.011509. No refit follows from that result.
Gated-minus-hybrid is exactly0, with interval[0,0], because it returns identical
rankings for every query; that degenerate interval is not evidence of temporal
method effectiveness. Query groups use exact normalized text only; cross-domain
family overlap remains unaudited.

## Benchmark-mask diagnostic and evaluation mismatch

After saving primary predictions, apply the published query-specific exclusion
mask to the complete BM25 ranking and backfill top100. Its nDCG10 stays0.163208,
while Recall100 becomes0.406667 versus full-corpus0.373333. This is a labeled
benchmark-condition diagnostic, never a primary routing feature. The official
mask therefore matters even when top10 quality stays unchanged in this sample.

This is not official BM25/E5 reproduction: analyzer, BM25 formula/parameters,
checkpoint and tie/truncation settings differ. Standard nDCG/recall use published
binary ID qrels; temporal LLM-judge scores are unmeasured. No oracle reranking,
LLM generation, paid APIs or fabricated temporal labels are used.

## Resources and verification

The first run built10,372 passage embeddings in63.126 seconds and saved a
verified reusable cache. Peak encoder allocated VRAM was975,283,200 bytes
(~930.1MiB); replay, which reused the corpus cache and encoded queries only,
peaked at493,329,408 bytes (~470.5MiB). These are different scopes and not
whole-process memory measurements. The build profile records2016 inputs at
the token limit, a potential-truncation count rather than exact truncations.
All raw text stays local. Tests overlapped part of the first embedding build;
no isolated speed or per-method latency comparison is claimed.

Two runs have byte-identical plan, predictions, per-query metrics and summary.
The first cache miss and replay cache hit are retained separately. All
**346 source-enabled tests passed**, including strict string-ID boundaries,
judgment uniqueness/disjointness, missing corpus positives, sentinel exclusions
and explicit mask backfill. Ruff/format/diff checks pass. The existing SQLAlchemy
deprecation warning remains. Ordinary tests perform no downloads or GPU jobs.

Local MLflow run `165b4a90a73d4415bb132d632b423230` is FINISHED and contains
only aggregate metadata. [Aggregate](../experiments/results/m4_tempo_iota_transfer_v1.json)

```bash
uv run --frozen --extra tracking --extra dense --extra routing python experiments/fetch_tempo_iota.py --download
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.tempo_transfer --output artifacts/m4/tempo_iota_transfer_v1
uv run --frozen --extra tracking --extra dense --extra routing python -m temporalproof.evaluation.tempo_transfer --output artifacts/m4/tempo_iota_transfer_replay_v1
uv run --frozen --extra tracking --extra dense --extra routing python experiments/export_tempo_transfer.py --run artifacts/m4/tempo_iota_transfer_v1 --replay artifacts/m4/tempo_iota_transfer_replay_v1 --output experiments/results/m4_tempo_iota_transfer_v1.json --mlflow
TEMPORALPROOF_REFERENCE_TESTS=1 uv run --frozen --extra tracking --extra dense --extra routing pytest -q
uv run --frozen --extra tracking --extra dense --extra routing ruff check .
uv run --frozen --extra tracking --extra dense --extra routing ruff format --check .
git diff --check
```

Use fresh outputs. Retrieval requires the already pinned local E5 checkpoint
and M4.20 model states in addition to TEMPO inputs. Fetching verifies10 bounded
source files (26.67MB total); it neither installs nor executes downloaded code.
Without --download the fetcher only verifies existing inputs.

Next predeclare an English temporal-intent/feature-coverage diagnostic using
Iota as observed development data and reserve another domain before evaluating
any changed method. Do not silently translate the fixed gate or train on other
domains' held-out judgments. Keep the zero-shot gate and full-corpus baselines
as controls; preserve the original research task and Company Policies result.
