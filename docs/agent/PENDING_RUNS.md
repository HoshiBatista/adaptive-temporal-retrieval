# Latest execution update — 2026-12-02

FC completed once: University/ToS/Law → validation → test447, all five jobs successful.
CPU prediction/metric replay and aggregate exports verified. See
[FC report](../final_cuda_report.md). No FC job is pending; do not rerun test447.
The older pending-run notes below describe their historical checkpoints.

# Pending runs — what still has to be executed

## Current (2026-12-01, evening)

1. **CUDA machine:** follow `docs/final_cuda_runbook_ru.md`: category slices for CUDA
   per-query files (CPU), FC GPU smoke, then `bash experiments/run_final_cuda.sh`
   (transfer×3 → validation → test447 once, under 1 h). Push the aggregates.
2. **Idle CPU:** E1 Rust latency benchmark (section 3 below).
Everything else below is historical.

State on 2026-11-30 at 23:40: **nothing is running.** The night queue was stopped at the
user's request after the A0 ablation control finished. Run the jobs below one at a time
on MPS (16 GB unified memory fits a single training job). Each command writes to a new
directory and refuses to overwrite.

## CUDA execution update — 2026-12-01

The original stopped Mac queue below is historical. The new CUDA queue
**finished successfully**: R2b full → R3 full → Version CE → A0–A4 → comparison.
Wall time1h43m24s; all checkpoints/config/dependency hashes verified. A0 exactly
reproduces CUDA R2b epoch1 weights. No job is running. Status/evidence:
`artifacts/cuda_20261201/queue_v1/status.json` and the
[completed execution record](../cuda_pending_runs_20261201.md).
Original MPS configs remain unchanged; CUDA copies/weights are separate.

Sections1–2 below are completed on CUDA; their MPS commands remain historical.
Remaining: E1 idle CPU timing and a combined T1/F1 pre-registration. VCE's
record-pool improvement did not transfer to alpha0.25 VAR-CE dev ranking, so
its adoption is not automatic. First diagnose that discrepancy on internal
dev with paired per-query evidence. No T1/F1 inference is authorized by this
completion note, and the historical M4.26 test exposure remains documented.

## Ordered CUDA follow-up — completed 2026-12-01

R3-based alpha0.25 validation replication and R4 CUDA parity reconstruction are now
completed; see `../var_ce_cuda_validation_report.md`. The new combined protocol is
`../combined_cuda_protocol.md`, and execution is `experiments/run_cuda_followup.py`.
It must be committed/pushed before T1 inference. Runtime state lives in
`artifacts/cuda_20261201/followup_queue_v1/status.json`; do not infer that it is idle
from the historical notes above. All11 follow-up jobs are finished: T1, cached router analysis,
procedure seeds and complete GPU timing. Verification/aggregate reports are in
`../cuda_followup_transfer_report.md`; **new F1 is still excluded**.

## Already done (for reference)

R1, R2a, R2b (`artifacts/r2b/full_v3`), R3 (`artifacts/r3/full_v1`), R4
(`artifacts/r4/full_v1`), VAR-CE internal dev + validation, T0 audit, E1 parity, and the
A0 ablation control (`artifacts/r2b_ablation/a0_control`). A0 reproduced the R2b epoch-1
internal-dev score exactly (0.2969) and the step-140 loss (1.7916).

## 1. R2b-A ablations A1–A4 (protocol frozen in `cd2b173`)

About 50 min each, about 3.5 h in total. They depend on nothing else.

```bash
for name in a1_no_siblings a2_no_lexical a3_in_batch_only a4_no_alias_protection; do
  caffeinate -i uv run --frozen python -m temporalproof.evaluation.dense_finetune \
    --config configs/experiments/r2b_ablation_${name}.json \
    --output-dir artifacts/r2b_ablation/${name}
done
uv run --frozen python -m temporalproof.evaluation.r2b_ablation \
  --runs artifacts/r2b_ablation --output artifacts/r2b_ablation/comparison_v1.json
```

Then update `docs/r2b_ablation_protocol.md` (add results), thesis §6.2.1, the experiment
log and the status.

## 2. Version CE with date counterfactuals (`version_ce_v1.json`, code in `0534932`)

About 55 min on MPS (about 267 steps). It starts from the R3 checkpoint.

```bash
caffeinate -i uv run --frozen python -m temporalproof.evaluation.version_ce \
  --config configs/experiments/version_ce_v1.json --output-dir artifacts/vce/full_v1
```

The run reports internal dev before and after training: record-pool version selection and
VAR-CE at α ∈ {0.25, 1.0}. If it improves version selection, the next step is to add a
checkpoint override to VAR-CE, freeze one config and score validation **once**. All of
this is internal dev and validation only.

## 3. E1 idle-machine latency benchmark (CPU, about 15 min, labels not read)

Run it last, on an otherwise idle machine.

```bash
OMP_NUM_THREADS=1 caffeinate -i uv run --frozen python -m \
  temporalproof.evaluation.rust_bm25_benchmark --output artifacts/e1/e1_v1.json
```

## 4. Combined held-out evaluation (do not run before its new pre-registration)

T1 transfer (`docs/t1_transfer_protocol.md`) and the final test
(`docs/final_test_protocol.md`) are **paused** and have never run. Before running them:

1. Write a combined pre-registration that keeps the frozen v1 artifacts unchanged and adds
   VAR-CE (and the version CE, if it is adopted) as additional pre-declared arms with fixed
   configs. Commit and push it before any held-out inference.
2. Run T1 on the three domains (about 3.5 h on MPS), then test447 once (about 30 min). The
   runners are `evaluation/transfer_t1.py` and `evaluation/final_test.py`. They currently
   evaluate the v1 arms only and need VAR-CE arms added first.

## Optional

- R2b seeds (V4): about 2 h per seed. Needs a seed-variant config.
- Thesis: fill the remaining TBD in `docs/thesis/` after steps 1–4.


## N1 nested router queue — completed 2026-12-01

Use `experiments/run_nested_router.py` only after its protocol/code/config have been
committed and pushed. Five sequential fresh E5/CE pairs generate1650 inner OOF targets
and score408 procedural outer train queries. No validation/test/transfer rerun.
Durable status: `artifacts/router_nested_cuda_v1/queue/status.json`; consult that state
before assuming the GPU is idle. Previous CUDA follow-up remains complete; do not rerun it.


N1 execution update:all9 jobs finished successfully at15:30:38 UTC (18:30 Moscow),
1h56m14s. Router's four primary comparisons are inconclusive; secondary always-global
fusion improves on fast. See `../router_nested_report.md` and verified aggregate exports.
The N1 queue is idle/completed and must not be launched again into the same outputs.
