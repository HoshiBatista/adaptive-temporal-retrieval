# NC3-L — selective-K GPU parity and incremental latency

Declared before this run. Descriptive engineering measurement on historically observed
N1 outer408; not a new held-out efficacy test. No fitting, tuning or winner selection.
Company validation/test447 and transfer inference are prohibited. Preserve FC/N1/NC2.

- Verify original N1 plan, committed outer summary, checkpoint and prediction hashes.
  Use the N1 outer R3 checkpoint, all408 sorted outer IDs and their frozen fast pools.
  Corpus/query text comes from the original verified archive; never export text.
- Four independently scored prefixes K10/25/50/100, alpha.25; CE normalization within
  prefix, stable fast-position ties, unchanged tail. Each call computes only its K
  logits. No reuse across K. Also report cached fast/K0 quality, without a timing claim.
- Single RTX5060Ti, CUDA required, FP32/eager, TF32off, max_length384,
  truncation only_second, batch64, dynamic per-batch padding. Use pinned original
  tokenizer and weights. CPU thread env1; concurrency1; reranker resident alone.
- Three warmup calls per K using the first3 outer IDs, excluded from measurements.
  Two full passes, four methods per query. Rotate method order by query index;
  reverse that order in pass2. No competing research GPU jobs, no downloads.
- Synchronize CUDA before and after each timed incremental operation. Timer includes
  passage lookup/list assembly, tokenization, CPU/GPU transfers, forward, z-score fusion
  and sorting. Excludes fast retrieval, feature/router computation, model loading,
  provenance/metric/parity checks and raw trace I/O. It is not complete request latency.
  Do not splice with GFL1 latency: different checkpoint, queries and resident models.
- Store raw logits/ranks/times per request before metric analysis, then report each K's
  nDCG10/Recall10/100, mean/p50/p95 incremental ms, sequential operations/s and pairs/s,
  per-pass summaries, peak process VRAM separately from setup/model-load time.
  Two sweeps give descriptive sample quantiles, not a population-p95 or significance.
- Compare fresh rankings against frozen NC1 prefix replay of N1 head100 logits:
  exact full/top10 rank counts, metric deltas and max absolute prefix logit difference.
  Also compare pass2 against pass1. Record discrepancies; do not silently relabel
  tolerance as exact parity or tune settings to make outcomes agree.
- Cached adaptive-budget quality is not live adaptive latency. This study measures
  fixed prefixes only. No quality/latency dominance or broad production-speed claims.
- Save started manifest/status, stream trace under ignored `artifacts/nc3_selective_k_v1`;
  refuse existing outputs, preserve failed attempts. Verify unchanged source/protocol
  at completion. Export aggregates to `experiments/results/nc3_selective_k_v1.json`.

Reproduce after protocol/code commit (fresh output paths required):
```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
.venv/bin/python -u -m temporalproof.evaluation.selective_latency
```
