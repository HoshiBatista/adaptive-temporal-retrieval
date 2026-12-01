# Complete warm GPU request latency — Company validation495

One RTX5060Ti16GB, concurrency1, sequential requests, CPU thread env1; Torch2.10.0+cu128,
WSL2. E5 and CE are resident together. Three warmups per method, rotating method order.
Each method executes independent lexical search, query embedding (batch1), dense search,
RRF, required features/routing/clustering and actual CE calls. These are local request
measurements, not HTTP/service/concurrent-load p95. No competing queue GPU job ran.

| Method | nDCG@10 | Mean ms | p50 ms | p95 ms | Sequential req/s | Routed fraction | Mean CE pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| fast | 0.345107 | 92.45 | 92.05 | 127.29 | 10.82 | 0.0000 | 0.00 |
| full_ce | 0.214872 | 301.96 | 294.51 | 449.52 | 3.31 | 1.0000 | 100.00 |
| var_ce | 0.345671 | 144.48 | 143.66 | 191.72 | 6.92 | 1.0000 | 17.16 |
| family_router | 0.346181 | 111.11 | 105.07 | 168.09 | 9.00 | 0.3131 | 5.02 |
| density_rule | 0.346970 | 109.64 | 103.77 | 167.84 | 9.12 | 0.3091 | 5.23 |

Setup excluded from request latency: lexical index24.26s,
model load5.80s, corpus encoding19.90s;
total49.97s. Peak allocated2083620864 bytes
(1.941GiB), reserved2162163712 bytes.

Candidate parity across methods was enforced for every query. Batch1 retrieval differs
from cached batch64 rankings on11/495 queries; measured quality is computed from saved
live rankings, not copied from the cache. Aggregate nDCG/recall happen to match, which
does not imply rank identity. Predictions were persisted before metrics.

The learned router reduces mean time relative to always-VAR but its quality advantage
is inconclusive. The fixed density rule has higher point quality and slightly lower
latency than the learned router; point dominance is not a paired-significance claim.
Full CE lowers quality and takes longer. Fast remains the conservative default; the
small Company VAR increment is not statistically confirmed. No new winner is selected
from this benchmark. Timing runs were not repeated; no throughput-under-load claim.

Evidence: `experiments/results/cuda_followup_20261201/request_latency.json` and
`latency_analysis.json`; original raw predictions stay ignored. Source/config/protocol
and exports passed the follow-up verifier. Rust E1 timing remains separately pending.

![Complete warm request quality versus mean latency](figures/cuda_followup_quality_latency.svg)

Figure: measured points on reused validation, no significance implied by point positions.
Reproduce with `uv run --frozen --extra tracking python experiments/plot_cuda_followup.py`.
