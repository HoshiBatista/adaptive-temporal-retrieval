# VAR-CE — cross-encoder reranking restricted to version families

**Result: the first deep path in the project that beats the fast path on validation.**
With within-family fusion α = 0.25, frozen before its single validation run, nDCG@10 rises
from **0.3407 to 0.3461**, Δ **+0.0055 [+0.0011, +0.0099]**, with 34 gains, 21 regressions and
440 unchanged queries. Recall@10 changes by +0.0051 [+0.0010, +0.0112] (4 gains, 0
regressions). The method scores **17.1 cross-encoder pairs per query instead of 100**
(1.26 s per query on CPU). Full R3 reranking of the same candidates scored 0.2052.

## Method

- The fast path is R2b (Kiwi BM25 + fine-tuned E5, RRF) top100. It fixes the order
  **between** near-duplicate families: components of character-trigram Jaccard ≥ τ = 0.5.
  τ was chosen from the fit-only V3 diagnostics (edge purity 0.93).
- A family is scored only if one of its members is in the top10 and it has at least two
  members in the top100. Its members are scored by the frozen R3 cross-encoder (epoch 2,
  checksum verified) and reordered only among the rank positions the family already
  occupies. A correct revision at rank 40 can therefore take the slot of its sibling at
  rank 3, while other documents keep their positions.
- Fusion inside a family: α·z(CE) + (1−α)·z(−fast rank).

## Development record (all configs committed before scoring)

| Step | Set | Result |
|---|---|---|
| v1, pure CE (`a047b01`) | internal dev, 190 | 0.3237 vs 0.3174, +0.0063 [−0.0115, +0.0239], 30/24/136 |
| v2, α grid {0.25, 0.5, 0.75, 1.0} (`1f7653c`) | internal dev | α 0.25: +0.0091 [+0.0027, +0.0165], 18/3/169 (selected); 0.5: +0.0068; 0.75: +0.0086; 1.0: +0.0063 |
| frozen α = 0.25 | **validation, 495, once** | **+0.0055 [+0.0011, +0.0099]**, 34/21/440 |

## Interpretation and limits

The cross-encoder is a strong version discriminator (R3 pool nDCG 0.788 versus BM25
0.707) but a poor ranker *across* documents. Restricting it to families keeps the fast
path's inter-family order and uses the cross-encoder only where it is competent. The R4
secondary result points the same way: full reranking hurts most where near-duplicate
density is high.

The effect is small, about 1.6% relative. Internal dev had been used several times, and α
was the best of four values there. Validation is the confirming set, scored once.
Transfer and test447 remain to be evaluated in the combined pre-registration. Timing is
CPU, measured while other jobs shared the machine.
