# R2a — Morphology-aware Korean BM25 versus whitespace BM25

R1 showed that first-stage recall is the dominant loss. R2a tests the cheapest lexical fix:
replace whitespace tokens with Kiwi content morphemes. **Recall@100 improves modestly but
reliably on train:** 0.3736 → 0.3917, paired delta **+0.0181** [+0.0034, +0.0323]. Train
queries without any positive in the top100 fall from 978 to 940. nDCG@10 gains are
small, and their intervals include zero on both partitions. Even at depth 300, Recall stays
near 0.48. Lexical matching alone cannot separate the corpus's many topically similar
policy clusters, so a learned first stage is needed (R2b).

Development partitions only. The test partition is not loaded for labels. Nothing is tuned.

## Protocol

- Same pinned archive, frozen split, full 30,000-passage corpus, BM25 k1 1.5 / b 0.75 /
  epsilon 0.25 and score-then-ID tie policy as M1/R1. Train 2,058 queries/1,994 groups;
  validation 495/462.
- **Whitespace arm:** `str.split`, exactly as M1/R1. Its per-partition nDCG@10 means
  (0.168573 / 0.159909) equal R1's, which checks the shared ranking path.
- **Kiwi arm (`kiwi_content_morphemes_number_unit_v1`):** kiwipiepy 0.25.1 with its
  bundled model 0.25.0 (Apache-2.0), default options and no typo correction. It keeps
  tags NNG, NNP, NNB, NR, NP, XR, VV, VA, SL, SH and SN, and drops particles, endings,
  affixes and punctuation. A number followed immediately by a bound unit noun becomes
  one token ("2022년", "6월", "6개월"), so dates and durations survive as units. Latin is
  casefolded. This policy was fixed before any retrieval run, and no alternative policy
  was tried.
- Paired group bootstrap, 2,000 draws, seed 1729. Top300 candidate lists for both arms are
  saved under ignored `artifacts/` for later train-only hard-negative mining.

## Results

| Partition | Metric | Whitespace | Kiwi | Δ (paired group 95% interval) |
|---|---|---:|---:|---|
| Train | nDCG@10 | 0.1686 | 0.1737 | +0.0052 [−0.0048, +0.0142] |
| Train | Recall@10 | 0.2198 | 0.2264 | +0.0066 [−0.0054, +0.0187] |
| Train | Recall@100 | 0.3736 | 0.3917 | **+0.0181 [+0.0034, +0.0323]** |
| Train | Recall@300 | 0.4740 | 0.4858 | +0.0118 [−0.0032, +0.0271] |
| Validation | nDCG@10 | 0.1599 | 0.1727 | +0.0128 [−0.0057, +0.0327] |
| Validation | Recall@10 | 0.2074 | 0.2352 | +0.0278 [+0.0005, +0.0569] |
| Validation | Recall@100 | 0.3689 | 0.3968 | +0.0279 [−0.0006, +0.0578] |
| Validation | Recall@300 | 0.4718 | 0.4749 | +0.0031 [−0.0261, +0.0336] |

Per-query nDCG@10 gains/regressions/unchanged are 392/369/1,297 on train and 101/89/305
on validation. Queries with no positive in the top100 number 978 → 940 on train and
240 → 208 on validation.

Cost: building the Kiwi index takes 17.5 s versus 0.18 s for whitespace, almost all of it
corpus tokenization. Mean per-query scoring and sorting is about 60 ms for both arms. That
is single-process CPU on macOS arm64, with query tokenization included for Kiwi. It is not
a load test and not reference hardware.

## Interpretation

Morphology removes particle mismatches such as "규정은" versus "규정". The effect is
consistent in direction but small, and the gain is mostly candidate recall rather than
top-10 ordering. Kiwi BM25 is adopted as the **lexical component for subsequent
development**, with whitespace BM25 kept as the historical M1 reference. This is a
development decision, not a claim of significant nDCG improvement.

Recall@300 stays below 0.49 under both tokenizers. Together with R1's finding that most
top10 errors come from different but topically related records, this motivates a dense
retriever fine-tuned in-domain on train with mined hard negatives. In-domain fine-tuning
can weight the discriminating details (dates, employee type, durations) that BM25 cannot.

## Reproduction

```bash
uv sync --frozen --all-extras
OMP_NUM_THREADS=1 uv run --frozen python -m temporalproof.evaluation.lexical_comparison \
  --output-dir artifacts/r2a/run_v1
uv run --frozen pytest -q tests/test_korean_bm25.py
```

One run took 331 s of CPU. The aggregate summary is committed as
[`experiments/results/r2a_korean_bm25_v1.json`](../experiments/results/r2a_korean_bm25_v1.json).
