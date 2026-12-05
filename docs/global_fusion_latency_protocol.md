# GFL1 — complete warm GPU request latency with global fusion

Declared 2026-12-05 before this measurement. FC quality outcomes are already known;
this is a descriptive cost benchmark, not a new held-out efficacy test or method selection.
Preserve FC protocol/configuration/results and never score Company test447 again here.

- Company validation495 only, sorted query IDs from the existing grouped split.
- Frozen CUDA R2b/R3 main-seed1729 checkpoints and config
  `configs/experiments/cuda_20261201/t1_combined.json`; verify existing input/weight hashes.
- Six methods: fast, full_ce, var_ce, family_router, density_rule, global_fused.
  Existing methods retain their prior definitions and selective CE skipping.
  Global fusion uses CE on fast head100, alpha0.25, global z-normalization of CE and
  negative fast rank, stable fast-position ties, unchanged tail. This is the FC formula;
  unlike family VAR it does not skip CE pairs or compute version-family clusters.
- One RTX5060Ti16GB; resident E5+CE, FP32 settings from existing portable models.
  Concurrency1, query embedding batch1, original CE batch/max lengths, CPU thread env1.
  No competing research GPU jobs. Three warmup requests per method, then all495 queries
  with rotating six-method order. Record machine/Torch, setup/index/model load/corpus
  encoding separately, CUDA synchronization around each complete request.
- Each request independently computes Kiwi BM25, query embedding, dense similarity,
  RRF and the method's actual features/clustering/CE/fusion. No cached request timing.
  Save live fast/reranked predictions before quality evaluation; enforce identical
  fast candidates across all methods on every query. Count drift versus cached batch64.
- Report nDCG@10/Recall on measured rankings, mean/p50/p95 request latency,
  sequential requests/s, CE pairs/routed fraction and peak allocated/reserved VRAM.
  Descriptive single sweep, no latency significance or population-p95 claim.
  Compare methods within this sweep; do not combine previous-machine points into a
  new matched Pareto curve or attach validation latency to FC test quality as one sample.
- Analyze global-fusion validation ranking parity against saved FC validation outputs
  on CPU; disclose batch1-versus-batch64 candidate/score differences. No thresholds,
  alpha or model choices change in response to these metrics.
- Raw ranks/logs remain ignored under `artifacts/cuda_20261205/global_latency_v1/`;
  export aggregate summary only to `experiments/results/global_latency_v1.json`
  and a report. Retain all failed attempts separately; no outcome-based reruns.

Reproduce (new output directory required):

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
.venv/bin/python -u -m temporalproof.evaluation.online_latency \
  --config configs/experiments/cuda_20261201/t1_combined.json \
  --include-global-fused --output-dir artifacts/cuda_20261205/global_latency_v1
```
