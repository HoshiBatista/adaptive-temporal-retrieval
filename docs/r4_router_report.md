# R4 — Adaptive fast/deep routing (ASTR) over fine-tuned retrieval

**Primary result: no routing signal for the full cross-encoder rerank.** On validation (495
queries, scored once), the learned router at b = 0.25 routes 32.5% of queries and reaches
nDCG@10 0.3004 against 0.3407 for the fast path. Against random routing at the same
fraction the difference is **+0.0038 [−0.0110, +0.0195]**, so the pre-registered primary
contrast includes zero. Every policy and budget scores below the fast path because the
deep path (full R3 rerank, 0.2052) is worse on average. The effect is highly heterogeneous:
a descriptive oracle routing 16.4% of queries would reach **0.3885**. Pre-deep features do
not locate those queries; this is scenario 3 of the pre-registered interpretation.

Notable secondary result: routing by **high near-duplicate density is significantly worse
than random**, −0.0185 [−0.0335, −0.0041] at b = 0.25. Full reranking hurts most where
many version families crowd the top10. This independently supports family-restricted
reranking (VAR-CE). Strict fast-ranking parity held for all 685 recomputed queries.
Router features cost 2.6 ms per query (MPS run). The fitting set had 33 improved queries
out of 190.

## Protocol amendment before the full run

This was added before any full R4 run, for T1. The fitted router (median imputer
statistics, missing-indicator columns, scaler, coefficients, intercept) and the
internal-dev budget thresholds are exported to `router_model.json`. A numpy re-implementation
reproduces the sklearn probabilities (unit-tested), so the transfer evaluation applies
exactly the frozen router. This changes output only.

## Engineering notes

- CPU smoke (`artifacts/r4/smoke_cpu_v2`) used smoke R2b/R3 inputs: 20 internal-dev and
  20 validation queries, with the R3 model trained for only 3 steps. It verifies the full
  pipeline and output schema. Its numbers are not results.
- The strict fast-ranking parity check fired as designed when smoke recomputed MPS-built
  R2b candidates on CPU: 15 of 40 queries differed, from device floating-point
  near-ties. In `--smoke`, mismatches are counted and reported. A full run must use the
  same device as R2b (MPS) and aborts on any mismatch.
- Router feature extraction cost about 8 ms per query on CPU in the smoke run.
- Thresholds taken from tied scores, such as integer date counts, can route fewer queries
  than the nominal budget. The achieved fraction is always reported, and random routing
  is matched to it.

## Question

The fast path is the R2b fine-tuned hybrid: Kiwi BM25 fused with fine-tuned E5. The deep
path reranks its top100 with the R3 fine-tuned cross-encoder, at a measured per-query cost.
R4 asks whether a router that sees only pre-deep information can recover most of the deep
path's quality while paying for it on a fraction of queries. The comparison is at a matched
budget, against random routing and against simple single-signal rules. This is the
project's main research question (ASTR). Earlier M4 routing failed because the deep path
was worse than the fast path, which left nothing to route toward.

## Protocol (fixed before any full run)

- **Config:** [`configs/experiments/r4_router.json`](../configs/experiments/r4_router.json).
- **Inputs.** Completed, non-smoke R2b and R3 runs. R3 must have reranked exactly the
  R2b candidate file (SHA-256 compared). The fast path is recomputed from the selected
  R2b checkpoint (checksum checked). The recomputed fused ranking must equal the saved R2b
  candidates for every query, or the run aborts.
- **Features (`pre_deep_v2`).** These are all available before the deep path runs.
  - The 15 M4 `pre_deep_v1` features: query length, explicit years, Kiwi/dense top10
    overlap and top-1 agreement, relative margins, hybrid entropy, insertion metadata
    and candidate text uniqueness. They are computed over the top100 of each list.
  - Four R1-motivated version-ambiguity features over the fused top10: mean and max
    pairwise character-trigram Jaccard, the count of explicit query dates, and the
    fraction of top10 passages that share an explicit date with the query.
  - No label, deep score or deep outcome is an input.
- **Fitting set.** The 190 internal-dev train queries, using R3's selected-model outcomes.
  Neither fitted model trained on them. They did choose both models' epochs, which is a
  mild selection bias disclosed here. The target is 1[deep nDCG@10 > fast nDCG@10].
- **Model.** Median imputation with missing indicators, standardization, and L2 logistic
  regression with C 1.0 and balanced class weights.
- **Budgets.** Routing thresholds are the (1−b) quantiles of each policy's
  **internal-dev** scores, with b ∈ {0.10, 0.25, 0.50}. The deployable policy never sees
  validation scores, so the achieved validation fraction is reported rather than forced.
- **Policies compared on validation (scored once).**
  - The learned logistic router.
  - Three rules: lowest hybrid margin, highest near-duplicate density, and most explicit
    query dates.
  - Random routing at each policy's *achieved* fraction, computed as an exact per-query
    expectation.
  - Fast-only and all-deep references.
  - An oracle that routes iff deep beats fast. It is descriptive only.
- **Primary contrast.** The learned router at b = 0.25 minus random routing at the same
  achieved fraction, validation nDCG@10, paired group bootstrap (2,000 draws, seed 1729).
  Secondary contrasts are each policy against fast and against random, the share of the
  all-deep gain retained, and the full learned quality–cost curve (b = 0.05…0.95).
- **Cost.** Added deep cost is the mean over queries of the routed queries' measured R3
  rerank seconds (MPS). Router feature extraction time is reported separately. These are
  single-machine development measurements, not reference-hardware latency.
