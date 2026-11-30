# R3 — In-domain listwise fine-tuning of the M3 cross-encoder (train only)

**Primary result is negative. The model is the strongest version selector so far.** On
validation (495 queries / 462 groups, scored once), reranking the R2b fast top100 with the
fine-tuned cross-encoder lowers nDCG@10 from **0.3407 to 0.2052**: Δ **−0.1355
[−0.1636, −0.1089]**, with 81 gains, 238 regressions and 176 unchanged queries.
Fine-tuning still helps relative to the zero-shot model (0.1121): +0.0931
[+0.0673, +0.1195]. Inside each record's own ten versions, however, the fine-tuned model
is the best version selector measured in the project: pool nDCG@10 **0.7882** against
0.7305 zero-shot, Δ +0.0577 [+0.0410, +0.0742]. Success@1 is 0.642 versus 0.501. The R1
validation references are 0.707 for BM25 and 0.720 for explicit-date overlap.

**Interpretation.** The cross-encoder separates revisions of one document well. Reordering
all 100 candidates, however, destroys the fast path's strong ordering *between*
documents. This motivates applying it only inside near-duplicate version families
(VAR/V3) and keeping the fast path's inter-family order.

Selection: epoch 2 on internal dev (0.0990 → 0.2007 → **0.2228**; fast path 0.3174).
Deep-path latency on Apple M3 MPS: mean **1,451 ms** per query for 100 pairs (p50 1,363,
p95 2,327). Training took about 55 min per epoch (292 steps).

## Why this experiment

M3 found that the zero-shot mMARCO MiniLM cross-encoder lowers nDCG@10 from 0.208 to
0.110 on hybrid candidates. R1 then showed that much of the remaining loss is version
selection among near-duplicate policy passages, which a generic relevance model is not
trained to resolve. R3 keeps **the same model and revision** and adds only in-domain
listwise supervision from the train split. That isolates the effect of fine-tuning.

## Protocol (fixed before any full run)

- **Config:** [`configs/experiments/r3_cross_encoder.json`](../configs/experiments/r3_cross_encoder.json).
- **Model:** `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` at 1427fd65, the same pinned
  checksums as M3. It produces one logit, uses FP32 and eager attention, and runs on Apple
  MPS through the new device-explicit `PortableCrossEncoder`. The M3 CUDA module is unchanged.
- **Data roles.** The fit, internal-dev and validation roles match R2b. Fit is 1,868 train
  queries. Internal dev is 190 train queries, selected by the same group hash, and is used
  only for epoch selection. Validation is 495 queries, scored once. Test is not loaded
  for labels.
- **Training groups.** Each training group is one published positive plus 7 negatives,
  mined with the R2b policy: 2 record siblings and 5 from the Kiwi BM25 top100,
  re-drawn per epoch. Positives and their text aliases are never negatives. Groups whose
  pool cannot supply 7 negatives are dropped and counted. Kiwi candidates are used rather
  than R2b fine-tuned candidates. Fine-tuned candidates would be biased toward the
  encoder's own training queries.
- **Loss and optimization.** Softmax cross-entropy with the positive in column 0. AdamW at
  lr 2e-5 with weight decay 0.01, 16 groups (128 pairs) per step, 10% warmup then linear
  decay, at most 2 epochs. Pairs are truncated to 384 tokens, passage side only.
  Gradient checkpointing, a forward chunk of 64 and padding to multiples of 32 are used
  for memory only.
- **Reranking.** The candidate pool is the frozen R2b fine-tuned hybrid top300 (SHA-256
  recorded). The top 100 are reordered by logit, ties keep first-stage order, and ranks
  101–300 are unchanged. Recall@100 is therefore preserved by construction.
- **Pre-registered contrasts on validation.**
  - Primary: fine-tuned CE minus the fast path (R2b fine-tuned hybrid), nDCG@10.
  - Secondary: zero-shot CE vs the fast path, and fine-tuned vs zero-shot CE.
  - Diagnostic: version selection inside each record's ten passages (R1 oracle pool),
    fine-tuned vs zero-shot.
  - All use a paired group bootstrap with 2,000 draws and seed 1729.
- **Cost.** Per-query deep-path latency is recorded on MPS: tokenization, forward of
  100 pairs and synchronization. This is an input for the R4 router. It is not
  reference-hardware latency.

## Protocol amendment before the full run

Added before any full R3 run started, for R4: after the epoch is selected, the reloaded
model also reranks the 190 internal-dev queries. Per-query fast/deep outcomes and
latency are saved to `internal_dev_per_query.jsonl`. This adds output only. Training,
selection and the validation contrasts are unchanged. Internal dev is out-of-sample for
both fitted models, but it also chose their epochs, which is a mild selection bias that
R4 must disclose.

## Engineering notes

- The CPU smoke runs (64 fit queries, 3 steps, 20 dev and 20 validation queries) consume
  the R2b smoke output and only verify the pipeline. The first smoke run exposed a
  key-name mismatch in the pool-contrast assembly. The fix is covered by a unit test.
