# E1 — Rust BM25: bit-exact parity with rank_bm25 and lexical-path latency

**Result: bit-identical scores, 145× faster lexical scoring.** On all 2,553 Company train +
validation queries over the full 30,000-passage corpus (Kiwi tokens), the Rust index produced
**0 queries with any score-bit difference** and **0 top300 differences** against
`rank_bm25`, and `average_idf` is equal. Single-thread score + top300 per query:

| Implementation | Mean | p50 | p95 | p99 |
|---|---:|---:|---:|---:|
| Python `rank_bm25` | 57.89 ms | 56.72 ms | 83.91 ms | 98.64 ms |
| **Rust (PyO3)** | **0.40 ms** | 0.40 ms | 0.50 ms | 0.55 ms |
| Kiwi query tokenization (shared) | 0.39 ms | 0.37 ms | 0.62 ms | 0.75 ms |

Speed-up: **145× (mean), 168× (p95)**. The whole lexical step (tokenization + scoring) costs
about 0.8 ms instead of 58 ms. Index build takes 0.10 s for Python and 0.11 s for Rust;
corpus tokenization (17.1 s) is shared.

Machine: Apple M3, macOS 26.5.1. No project job was running, and the system load average
was about 2.3 from desktop applications. There were 20 warm-up queries, the call order
alternated per query, and `OMP_NUM_THREADS=1`. This is a development-machine measurement,
not the reference GPU host. The CUDA full-request latency (fast path p50 92 ms) used the
Python index. The share of that latency the Rust index would remove there has not been
measured on that host. Aggregate: `experiments/results/e1_rust_bm25_v1.json`.

## Why

The fast path's lexical arm (Kiwi BM25, R2a) runs through Python `rank_bm25`, which
scores every passage for every query term in Python loops. It cost about 60 ms per query
on an idle Mac (R2a). The router (R4) trades quality against cost, so a cheaper fast path
moves the whole quality–cost frontier. This is a measured reason to use Rust. Rust is not
added for its own sake: the project rules allow it only with benchmark justification.

## Design

- `rust/bm25` is a PyO3 0.30 extension built with maturin as the optional `rust` extra
  (`[tool.uv.sources]` path dependency). The pure-Rust core has no Python dependency, and
  `cargo test` runs without the `python` feature.
- **Bit-exact scoring.** The implementation reproduces `rank_bm25.BM25Okapi` 0.2.2 operation
  by operation:
  - IDF values are summed in first-appearance order, so `average_idf` and the ε floor for
    negative IDF match exactly;
  - each contribution is `idf · ((tf·(k1+1)) / (tf + k1·((1−b) + (b·dl)/avgdl)))`, with
    the same parenthesization, no fused multiply-add, and IEEE `f64`.
- **Inverted index.** In Python, a passage without a query term receives exactly `+0.0`
  for that term, so skipping it changes no bit. Repeated query terms are added once per
  occurrence, and unknown terms add nothing, as in Python.
- **Ranking.** Top-k is ordered by score descending, then corpus position. Positions are
  sorted by global document ID, so the order equals `TokenizedBM25`'s
  `lexsort((doc_ids, -scores))`. Ties and ±0.0 compare equal.
- Tokenization is unchanged: Kiwi `kiwi_content_morphemes_number_unit_v1` in Python.
  `RustTokenizedBM25` is a drop-in for `TokenizedBM25`.

## Verification so far

- Rust unit tests (3) cover duplicate and unknown terms, tie order and empty-corpus
  rejection. `cargo clippy --features python -- -D warnings` and `cargo fmt --check` pass.
- Python tests (27):
  - 25 seeded random corpora with small vocabularies, which produce many ties and
    negative-IDF terms. Every score is bit-identical to `rank_bm25` and `average_idf` is
    equal.
  - A Hangul corpus where rankings equal `TokenizedBM25`.
  - Input validation.
- Company Policies smoke run (100 train queries, full 30,000-passage corpus, Kiwi tokens):
  0 queries with any score bit difference and 0 top300 differences. Timing on a heavily
  loaded machine (concurrent MPS training and a CPU encoding job) was 338 ms (Python)
  versus 1.9 ms (Rust) mean per query for score + top300. These loaded-machine numbers
  are **not** the reported result.

## Pending (historical note)

The full E1 run uses all 2,553 train + validation queries on an idle machine. It covers
build times, Kiwi query tokenization and score + top300 latency (mean/p50/p95/p99),
together with the parity counts.

```bash
OMP_NUM_THREADS=1 uv run --frozen python -m temporalproof.evaluation.rust_bm25_benchmark \
  --output artifacts/e1/e1_v1.json
```

Building the `rust` extra (`uv sync --frozen --all-extras`) requires a Rust toolchain
(tested with rustc 1.97.1). Without it, install the other extras explicitly.
