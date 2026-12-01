# Frozen R3 VAR-CE validation replication on CUDA

2026-12-01; Company validation495 (462 fixed groups), no new test evaluation.
Config: `configs/experiments/cuda_20261201/var_ce_frozen.json`.
Raw run: `artifacts/cuda_20261201/var_ce_validation_v1`.
Aggregate evidence: `experiments/results/cuda_followup_20261201/var_ce_company.json`.

| Method | nDCG@10 | Recall@10 |
|---|---:|---:|
| CUDA R2b FT hybrid | 0.3451068883 | 0.4212121212 |
| Frozen R3 family VAR, alpha0.25 | 0.3456712887 | 0.4193602694 |
| Paired delta | +0.0005644004 | -0.0018518519 |
| Group-bootstrap95% interval | [-0.0041194357,+0.0051936924] | [-0.0073899226,+0.0028681843] |

31 gains /25 regressions /439 unchanged nDCG outcomes. The positive Mac validation
advantage is **not confirmed** by this reconstruction: the interval includes zero.
No alpha or synthetic VCE checkpoint is selected from these outcomes. The old runner
summary's generic `alpha_selection` wording is retained as raw evidence, but only one
predeclared alpha was evaluated; no validation choice occurred.

R2b/R3 selected CUDA checkpoint digests are recorded in the aggregate and combined
input manifest. CUDA retraining is not weight-identical Mac checkpoint reproduction;
therefore this is not a hardware-only causal comparison. Dataset, query split and
fixed method settings are preserved. Published incomplete judgments remain unchanged.

Mean17.1576 family CE pairs/query (median16; one no-family query), versus100 full-CE
pairs. Measured mean48.0332ms covers clustering and family-only inference on cached
candidates; it excludes retrieval and is **not** complete request p50/p95. Complete
request timing is separately preregistered as the last queue job.

Classic CUDA R4 recomputation matched all685 saved fast rankings exactly. A new
family-CE router fits190 Company train internal-dev outcomes (17 positive gains).
Company validation at nominal25% threshold routes155/495 (31.313%): learned
nDCG0.3461812, density matched-calls0.3469702. Learned-minus-random95% interval
[-0.0015596,+0.0032843]; learned advantage is not established. This validation is reused
development evidence, not untouched confirmation. Router policies are frozen before
transfer, and no policy is adopted from validation point estimates.

Validation: full CPU tests with reviewed upstream-reference checks, Ruff lint/format
and `git diff --check`; optional Rust extension remains unbuilt. GPU inference for this
Company replication and ranking-parity reconstruction completed successfully. New T1,
additional seeds and complete request timing are specified in `combined_cuda_protocol.md`.

Exact preparation checks (2026-12-01):

```bash
TEMPORALPROOF_REFERENCE_TESTS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
uv run --frozen --extra dense --extra routing --extra tracking --extra korean pytest -q
uv run --frozen ruff check .
uv run --frozen ruff format --check .
git diff --check
uv run --frozen --extra dense --extra routing --extra korean python \
  experiments/run_cuda_followup.py --plan-only \
  --queue-dir artifacts/cuda_20261201/followup_plan_v1
```

Full suite:488 passed,1 skipped (unbuilt optional Rust), existing MLflow/SQLAlchemy
warning. The subsequent setup-timing metadata change passed its targeted synthetic
latency contract again. Ruff lint/format and diff checks pass. The plan-only run
verified frozen input hashes and all new output paths without transfer inference.
