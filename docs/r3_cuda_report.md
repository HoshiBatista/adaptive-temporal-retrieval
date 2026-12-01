# R3 CUDA reconstruction — 2026-12-01

The selected epoch2 cross-encoder reaches validation nDCG@10 **0.214872**,
below the fine-tuned fast hybrid **0.345107**. Primary delta **−0.130235**,
group95% interval **[−0.159384,−0.102206]**. The full-depth deep path is harmful
and is not adopted as the default. It improves over zero-shot CE0.112905,
but that secondary comparison does not reverse the primary conclusion.

The [CUDA config](../configs/experiments/cuda_20261201/r3_cross_encoder.json)
changes device only. It consumes the verified CUDA R2b candidate artifact;
its dependency summary/candidate checksums were verified. Fit1868 queries,
internal dev190, validation495/462 groups; each epoch has4667 groups/292 steps.
Internal-dev rerank nDCG rises0.099449→0.190183→0.219804, selecting epoch2.
No test inference is run. CUDA and Mac weights are separate reconstructions.

| Validation arm | nDCG10 | Recall10 | Recall100 |
| --- | ---: | ---: | ---: |
| Fast hybrid | 0.345107 | 0.421212 | 0.651852 |
| Zero-shot CE | 0.112905 | 0.156566 | 0.651852 |
| Fine-tuned CE | 0.214872 | 0.300673 | 0.651852 |

Fine-tuned CE gains91 queries, regresses235 and leaves169 unchanged versus
fast. Recall100/300 is unchanged because only the top100 ordering changes.
Record-local version-pool nDCG improves0.730498→0.787436 versus zero-shot CE,
delta+0.056938, interval[+0.040178,+0.073456]. This diagnostic uses a provided
record pool and is distinct from full retrieval ranking.

Measured validation CE processing mean225.805ms,p50213.009ms,p95364.293ms,
concurrency1, includes tokenization/forward/device synchronization for top100;
not complete retrieval or a load test. Raw summary latency_scope retains the
old word MPS, but its device profile and actual execution are CUDA; the export
explicitly clarifies the legacy label without rewriting original evidence.
The GPU job finished in about25m32s including preprocessing/evaluation.

Selected checkpoint:
`artifacts/cuda_20261201/r3_full_v1/checkpoint_epoch2/model.safetensors`, SHA256
`c8f22b72b41bdbe902f4a8606a7af636f44c9aea3db49c6fbc8d20c17e598afd`.
Its actual weight hash and both epoch checkpoints were verified. The compact
queue state did not store R3's selected hash because it lives in epochs;
the verified export derives it from selected_epoch and the matching file.

[Aggregate](../experiments/results/cuda_20261201/r3_full.json) ·
[Queue manifest](../experiments/results/cuda_20261201/manifest.json).
Weights/ranks/text remain local. No independent rerun or multi-seed claim.

```bash
uv run --frozen --extra dense --extra routing --extra tracking --extra korean python -m temporalproof.evaluation.rerank_finetune --config configs/experiments/cuda_20261201/r3_cross_encoder.json --r2b-dir artifacts/cuda_20261201/r2b_full_v1 --output-dir artifacts/cuda_20261201/r3_full_v1
```

Use fresh outputs; see [execution record](cuda_pending_runs_20261201.md).
