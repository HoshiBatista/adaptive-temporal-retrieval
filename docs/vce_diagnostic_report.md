# VCE-D1 — Paired diagnosis of pool gains versus retrieval regression

The new GPU diagnosis reproduces all original VCE internal-dev means exactly.
It adds paired outcomes for190 training-dev queries in184 groups. The primary
VCE-minus-R3 VAR-CE delta at fixed alpha0.25 is **−0.010507**, group95%
interval **[−0.017958,−0.003518]**. The previously observed pool nDCG point
increase is not statistically established: delta **+0.011248**, interval
**[−0.007670,+0.029581]**. VCE is not adopted as the family reranker.

## Fixed diagnostic

[Configuration](../configs/experiments/vce_diagnostic_cuda_v1.json), SHA256
`03b180ce67641b7390135f5af903e5dc3415b57fb6a64dd3d32d30a33b19d777`, was written
before new inference. It pins the CUDA R3/VCE weights and R2b candidate hash,
internal-dev group selection, family tau0.5/depth100/touch-top10/min-size2,
original alphas0.25 and1.0, seed1729 and2000 paired-group bootstrap draws.
This is retrospective diagnosis of observed train-development outcomes, not
new confirmation or model/alpha selection. No model is fitted; no validation,
transfer or final-test inference is run. Existing source/weight files stay intact.

Both models score the same record-local pools and same selected family members,
using CUDA FP32, pair length384 and batch64, as the original VCE evaluation.
All predictions from both models are saved before qrel evaluation. Text-only
family clustering and candidate selection do not read judgments. Published
training labels enter only the outcome calculations. All before/after means
match the earlier aggregate within1e-12, so this is not a changed operating point.

| Metric, VCE minus R3 | Delta | Paired-group95% interval |
| --- | ---: | ---: |
| VAR-CE alpha0.25 nDCG10, primary | −0.010507 | [−0.017958,−0.003518] |
| VAR-CE alpha1.0 nDCG10 | −0.001111 | [−0.012287,+0.010810] |
| Record-pool nDCG10 | +0.011248 | [−0.007670,+0.029581] |
| Record-pool success1 | +0.052632 | [−0.010526,+0.115214] |

Secondary intervals are descriptive without multiple-comparison adjustment.
Do not replace the primary with a favorable secondary or infer a general
causal effect from repeated-use development data. The pool gain's uncertainty
weakens the premise that specialization consistently improved version choice.

## Query-level mismatch and family provenance

At alpha0.25,7 queries improve,17 regress and166 retain their quality compared
with R3. Of82 queries whose local-pool nDCG improves,74 have unchanged retrieval,
5 regress and3 improve. This shows why local-pool means cannot substitute for
evidence retrieval evaluation. IDs2683 and2808 each regress−0.306574; ID733
regresses−0.226294. Largest gain ID623 is+0.193426. Only IDs/deltas are public.

There are760 selected query-family instances;48 span multiple source records.
Source records are a provenance proxy, not gold version chains. A post-hoc
join finds4 retrieval regressions on queries with any mixed-source family
and13 on queries with single-source selected families. Thus source mixing
alone is not a sufficient explanation. The raw candidate judgments are incomplete;
unjudged passages are not established irrelevant, and no family-validity gold
labels are manufactured.

Saved-rank exploration also finds144 queries with changed alpha0.25 rankings.
None changes that blended order while preserving its entire pure-CE order.
This does not support a simple claim that unchanged CE ranks plus score-spacing
changes caused the regression. These exploratory counts were added after seeing
outcomes and are labeled post-hoc; they do not prove a causal training mechanism.
A separate training-negative ablation would be required to test the contribution
of real siblings versus date/duration counterfactuals.

## Verification and reproduction

Both checkpoint files, original candidate/VCE summary hashes and frozen split
are verified. Original means match, all raw paired predictions and outcomes are
saved locally, and source/evidence hashes are in the
[aggregate](../experiments/results/vce_diagnostic_cuda_v1.json). No raw text,
logits, ranks, weights or per-query files are committed. This stage uses inference
on the existing GPU models only and makes no service-latency claim.

All **471 source-enabled tests passed**, with1 optional native Rust skip and
the existing SQLAlchemy warning. New CPU tests verify provenance-mixture
calculation and that a pool gain does not imply a retrieval gain. Ruff/format/
diff checks pass. No checkpoint is changed or retrained to obtain this result.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
uv run --frozen --extra dense --extra routing --extra tracking --extra korean python -m temporalproof.evaluation.vce_diagnostic --output artifacts/cuda_20261201/vce_diagnostic_v1
uv run --frozen --extra dense --extra routing --extra tracking --extra korean python experiments/export_vce_diagnostic.py --run artifacts/cuda_20261201/vce_diagnostic_v1 --output experiments/results/vce_diagnostic_cuda_v1.json
TEMPORALPROOF_REFERENCE_TESTS=1 uv run --frozen --extra dense --extra routing --extra tracking --extra korean pytest -q
```

Use fresh outputs and the verified local CUDA checkpoints. Next predeclare a
train-only negative-policy ablation separating real siblings, date shifts and
duration shifts before training another VCE. Keep R3 as the frozen control,
alpha0.25 as the retrieval endpoint and the source pool unchanged. T1/F1 remain
paused under the combined pre-registration requirement.
