# R2b CUDA reconstruction — 2026-12-01

The selected epoch3 model reaches validation495 hybrid nDCG@10 **0.345107**,
versus zero-shot hybrid **0.192729**. Delta **+0.152378**, paired-group95%
interval **[+0.131010,+0.175212]**. This confirms an in-domain development gain
on this CUDA run; it is not a new held-out or multi-seed transfer result.

The original MPS config is preserved. Its [CUDA copy](../configs/experiments/cuda_20261201/r2b_e5_finetune.json)
changes device only. Fit1868 queries; internal dev190 train queries; validation495
queries/462 groups. Epoch selection uses internal-dev dense nDCG only:
0.133234 at epoch0,0.289376 at1,0.319886 at2,0.320189 at3. No test scoring.

| Arm | Validation nDCG10 | Recall100 |
| --- | ---: | ---: |
| Kiwi BM25 | 0.172718 | 0.396801 |
| Zero-shot dense | 0.142912 | 0.362357 |
| Zero-shot hybrid | 0.192729 | 0.439394 |
| Fine-tuned dense | 0.333329 | 0.683502 |
| Fine-tuned hybrid | 0.345107 | 0.651852 |

Training used4667 examples/146 steps per epoch, three epochs of the frozen
schedule, seed1729, FP32/eager attention, TF32 off, one RTX5060Ti16GB.
Epoch training times were287.4/293.4/289.9s; corpus/query encoding22.4s
zero-shot and22.3/21.8/21.2s afterward. Whole job wall time was about21m35s,
including Kiwi mining and evaluation. These are not service-load timings.
The portable zero-shot validation100 score0.150230 differs from M2 CUDA0.150042;
retain that baseline mismatch instead of claiming bitwise M2 reproduction.

Selected checkpoint:
`artifacts/cuda_20261201/r2b_full_v1/checkpoint_epoch3/model.safetensors`, SHA256
`c1e1a597e16fe0bd2299d00c8cfdf1e732d56a61d6d5bab4c3a914c7f0cb023b`.
All epoch files were checksum-verified. CUDA A0's one-epoch checkpoint exactly
matches this full run's epoch1 weights; this does not imply equality with MPS.
New weights, per-query results and mined candidates remain ignored/local.

[Aggregate](../experiments/results/cuda_20261201/r2b_full.json) ·
[Queue manifest](../experiments/results/cuda_20261201/manifest.json).
The aggregate retains original config/source hashes, hardware, means and intervals.
Single seed, repeated-use validation and residual semantic-family overlap remain
limitations. No tuned model is selected from ablation validation results.

```bash
uv run --frozen --extra dense --extra routing --extra tracking --extra korean python -m temporalproof.evaluation.dense_finetune --config configs/experiments/cuda_20261201/r2b_e5_finetune.json --output-dir artifacts/cuda_20261201/r2b_full_v1
```

Use a new output directory for a new run. Environment and verification are in
[the CUDA execution record](cuda_pending_runs_20261201.md).
