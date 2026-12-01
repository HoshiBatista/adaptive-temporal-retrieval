# Completed CUDA training queue — 2026-12-01

Repository updated by fast-forward from ebc8e6e to **42e2fba** (34 commits).
The user requested the pending GPU work and explicitly authorized reconstruction
of the missing R2b/R3 checkpoints on this machine. Original Mac artifacts
`artifacts/r2b/full_v3` and `artifacts/r3/full_v1` are absent here.

## Fixed scope and provenance

The new configs in [cuda_20261201](../configs/experiments/cuda_20261201/) copy
the published MPS configs. The only parameter change is device=cuda; Version CE
also points to the new GPU R2b/R3 output directories. Seed, fit/internal-dev
partition, epochs, negatives, loss, batch sizes, truncation, learning rate and
schedule stay fixed. New CUDA weight hashes are not expected to match MPS.
Model/epoch selection still uses internal-dev training groups only.

The queue runs on one RTX5060Ti16GB, FP32/eager attention, TF32 disabled,
OMP/MKL/OpenBLAS threads1, local pinned base models, offline model loading.
Only one GPU job runs at a time. Each job requires a fresh output directory.
The job/code/config hashes and device profile are retained. The runner stops
on a failed job or changed source/config before starting another job; outputs
and error logs are preserved. No paid API or external training service is used.

## Dependency order

| Order | Job | Output under artifacts/cuda_20261201 |
| --- | --- | --- |
| 1 | Full R2b reconstruction,3 epochs | r2b_full_v1 |
| 2 | Full R3 reconstruction from the new R2b candidates | r3_full_v1 |
| 3 | Version CE from the selected new R3 checkpoint | vce_full_v1 |
| 4–8 | R2b-A A0 control and A1–A4 on the same CUDA hardware | r2b_ablation/a0_control … a4_no_alias_protection |
| 9 | Frozen ablation contrasts with95%/Bonferroni intervals | r2b_ablation/comparison_v1.json |

A0 is rerun on CUDA even though it completed on Mac: compare GPU ablations
with a GPU control, not a numerically different MPS run. The comparator's
published Mac epoch1 dev value0.2969 is a historical reference, not a CUDA
bit-equality requirement. These are development/validation experiments; their
results will not replace a held-out protocol after outcome inspection.

T1 and F1 remain paused under the current pending-run instructions. The E1
idle CPU benchmark is not part of this GPU queue. No held-out evaluation is
started. The earlier M4.26 experiment already observed Company Policies
test447 for older methods; any later F1 report must retain that provenance
rather than claim this same split's labels have never been evaluated.

## Verified completion and evidence

- 469 source-enabled tests passed;1 optional native Rust test skipped because
  the rust extra is not built;1 existing SQLAlchemy deprecation warning.
- Ruff, formatting and diff checks pass.
- Explicit synthetic CUDA smoke executed full backward/AdamW/checkpoint save/
  reload for both adapters. E5 peak allocated2.80GiB, CE3.22GiB. Losses were
  finite. These are pipeline checks, not research scores or full-job peaks.
- All nine jobs finished successfully between08:23 and10:07 Moscow time,
  total6203.9s (1h43m24s). All epoch/selected checkpoint hashes and dependencies
  were verified. A0 exactly matches the full CUDA R2b epoch1 weights.
- R2b hybrid validation nDCG0.345107; full R3 CE0.214872 regresses versus fast.
  VCE improves record-pool dev selection but harms alpha0.25 VAR-CE dev quality.
  A1/A3 dense ablations are harmful after the four-comparison correction.
- Cached ablation comparison re-computation is byte-identical. Aggregate-only
  exports are committed; weight files and per-query evidence remain local.

Live state is authoritative at
`artifacts/cuda_20261201/queue_v1/status.json`. Launcher PID is recorded in
`artifacts/cuda_20261201/queue_pid.json`; each job's PID/log/status and summary
hash are recorded in the queue state. Logs are written to
`artifacts/cuda_20261201/queue_v1/<job>.log`; R2b also writes its own log.txt.

The detached runner finished normally; no training job remains running.
Do not launch the same queue again over existing outputs. Exported results:
[R2b](r2b_cuda_report.md), [R3](r3_cuda_report.md),
[Version CE](version_ce_cuda_report.md), [ablations](r2b_ablation_cuda_report.md),
[manifest](../experiments/results/cuda_20261201/manifest.json).
Historical raw summaries retain some MPS text labels; exported clarifications
and actual CUDA device profiles identify the measured hardware correctly.

## Commands used

```bash
uv sync --frozen --extra dense --extra routing --extra tracking --extra korean --group dev
uv run --frozen --extra dense --extra routing --extra tracking --extra korean ruff check .
uv run --frozen --extra dense --extra routing --extra tracking --extra korean ruff format --check .
TEMPORALPROOF_REFERENCE_TESTS=1 uv run --frozen --extra dense --extra routing --extra tracking --extra korean pytest -q
```

[CUDA smoke](../experiments/cuda_training_smoke.py) and
[queue runner](../experiments/run_cuda_pending.py) are explicit opt-in scripts;
normal unit tests perform no training/downloads. The queue's status records
the exact Python commands for every run. Model weights, optimizer results,
per-query artifacts, queue state and logs remain ignored/local.

To verify all local weight/config/dependency hashes and regenerate public
aggregates at a fresh output directory:

```bash
uv run --frozen --extra dense --extra routing --extra tracking --extra korean python experiments/export_cuda_results.py --output-dir /tmp/cuda-results-export
```

This exporter copies only explicit aggregate summaries after validating every
completed job, all checkpoint files and R2b→R3→VCE dependencies. It neither
runs training nor uploads weights. The new research step is a train/internal-
dev diagnosis of VCE's pool-versus-retrieval discrepancy before adopting it.
T1/F1 remain paused under the combined-protocol requirement.
