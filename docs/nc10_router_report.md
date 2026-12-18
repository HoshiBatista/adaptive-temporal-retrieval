# NC10 semantic/risk development diagnostic

Same NC9 fixed E5 and409queries excluded from teacher fits. Router train275/score134
in disjoint groups, PCA32fit on training embeddings only. Four predefined contrasts,
Bonferroni98.75%group intervals. No HPO or external-score selection.

- Semantic-minus-manual gain policy: delta+.003587, CI[-.012130,+.022443].
- Semantic-minus-manual risk policy: delta+.001153, CI[-.010419,+.013462].
- Risk-minus-gain manual policy: delta+.000302, CI[-.014283,+.016532].
- Risk-minus-gain semantic policy: delta-.002132, CI[-.016622,+.009790].

All intervals include0: no established superiority/equivalence or guaranteed protection
from harm. Training risk targets add the negative part of gain with fixed weight1.
Reported harm threshold.05was fixed before outcomes; costs are pair proxies, not latency.
These are previously observed development queries, not independent confirmation.

[Numeric export](../experiments/results/nc10_router_v1.json). Source/embedding/prediction
hashes recorded; CUDA FP32 query encoding, no CE refit. First pre-metric attempt retained;
its teacher-provenance binding error was corrected without outcome-based selection.
