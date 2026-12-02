# FC: frozen final CUDA comparison, 2026-12-02

Executed source `e1f05de`, unchanged frozen protocol/config and main-seed CUDA checkpoints.
Five jobs ran University → Terms of Service → Law → validation → test447, once each.
GPU inference ended19:15:21 Moscow; CPU verification/export ended19:15:53.
Total supervised wall time1h1m22s. An interrupted preliminary validation smoke was
repeated in a new directory after a server restart, before full FC/test inference.
No full job or test was retried.

## Primary test447 (435 groups)

| Arm | nDCG@10 | Recall@10 | Recall@100 |
|---|---:|---:|---:|
| e5_zero_shot_hybrid | 0.178135 | 0.225056 | 0.424478 |
| fast | 0.328986 | 0.414485 | 0.639933 |
| global_fused | 0.347795 | 0.437136 | 0.639933 |
| var_ce | 0.331632 | 0.415604 | 0.639933 |

| Contrast | Paired delta | Group98.3333% interval | Confirmed |
|---|---:|---|---|
| F1_fast_vs_zero_shot_hybrid | +0.150851 | [+0.123856,+0.179565] | True |
| F2_var_ce_vs_fast | +0.002646 | [-0.002310,+0.008529] | False |
| F3_global_fused_vs_fast | +0.018810 | [+0.001894,+0.034611] | True |

Fine-tuned hybrid and global fusion improve over their predeclared controls after
Bonferroni correction across three primary contrasts. Family VAR improvement is not
established; an interval crossing zero does not establish zero effect. Global fusion
was tested against fast, not directly against VAR: this does not prove a significant
global-versus-VAR difference. These results do not establish learned routing superiority.

## Secondary transfer: global fusion minus fast

| Domain | Delta | Group98.3333% interval |
|---|---:|---|
| university | +0.032741 | [+0.025915,+0.038696] |
| terms_of_service | +0.010458 | [+0.006655,+0.015471] |
| law | +0.034002 | [+0.027279,+0.041424] |

All three predeclared transfer lower bounds are positive. Transfer fast/VAR arms were
already observed in T1 and are repeated for parity, not fresh tests. Validation is
reused descriptive evidence. All outcomes/categories are retained in the JSON exports.

## Integrity and limits

- Rankings were saved before metric computation. All five jobs' means, paired intervals
  and category slices replayed from saved predictions on CPU without model inference.
- Frozen source/config/protocol/model hashes checked; published aggregate files match
  original summary SHA-256 values. See `verified_manifest.json` and `source_commit.txt`.
- Raw text, per-query ranks, dataset files and neural weights remain ignored locally.
- Test447 had earlier M4.26 exposure; FC is a final frozen comparison, not a pristine
  first test. Synthetic corpora share generation characteristics; valid-time gold and
  real-world generalization remain unestablished. No full-request latency claim from FC.
- Frozen text-generator output is available locally at
  `artifacts/cuda_20261201/fc_execution_v1/fc_fill.md` for thesis review. It is not
  automatically inserted into thesis chapters by this result commit.

Protocol: `final_cuda_protocol.md`; runbook: `final_cuda_runbook_ru.md`.
Aggregates: `experiments/results/final_cuda_v1/`. Never rerun the single-use test.
