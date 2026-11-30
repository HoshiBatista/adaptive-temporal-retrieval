# R2b — In-domain contrastive fine-tuning of E5-small (train only)

**Status: protocol frozen before the full run; validation results pending.** This commit
pre-registers the method, data roles and contrasts. The full MPS run (`full_v3`) was in
progress at commit time. Its only observed outcome so far is the epoch-selection metric:
internal-dev dense nDCG@10 is 0.1332 zero-shot and 0.2969 after epoch 1. Internal dev is
train groups held out from fitting. No validation metric had been computed.

## Protocol (fixed before the full run)

- **Config:** [`configs/experiments/r2b_e5_finetune.json`](../configs/experiments/r2b_e5_finetune.json),
  SHA-256 `3e9ade26993f22c6963d52d3f838d6d2b3d61dbf92e1d8a3be79b0078e7b1ff2`.
- **Base model:** pinned `intfloat/multilingual-e5-small` 614241f6 (MIT), FP32, eager
  attention, mean pooling + L2, `query: `/`passage: ` prefixes, as in M2. The new
  device-explicit `PortableE5` runs on Apple MPS. The CUDA-only M2 encoder is unchanged.
- **Data roles.**
  - *Fit:* 1,868 train queries.
  - *Internal dev:* 190 train queries. Whole train groups are selected by
    `sha256("1729:r2b-internal-dev:<min group query id>") mod 10 == 0`. Internal dev is
    used **only** to choose the epoch.
  - *Validation:* all 495 queries/462 groups, scored once for the selected epoch.
  - *Test:* not loaded for labels.
- **Training examples.** There is one example per (fit query, published positive).
  Each example gets 7 hard negatives, re-drawn per epoch with a deterministic hash:
  - 2 judged record siblings (non-gold `docs_ko` of the same record);
  - 5 passages from the Kiwi BM25 top100 (R2a tokenizer) of that query.
  Missing siblings are filled from the ranked pool. Positives and their **text aliases**
  (same normalized text as any positive, the M4.11 trap) are never negatives.
- **Loss.** InfoNCE over in-batch positives plus all hard negatives, temperature 0.05.
  Columns relevant to the row's query, or aliases of its positives, are masked out,
  except the row's own positive.
- **Optimization.** AdamW, lr 2e-5, weight decay 0.01, batch 32 examples, linear warmup
  10% then linear decay over 3 epochs. Query max 128 tokens; passage max 256 in training
  and 512 at inference. Gradient checkpointing is on (see deviations). Seed 1729.
- **Retrieval.**
  - Exact cosine over all 30,000 passages; ties broken by ID.
  - Hybrid = RRF(offset 60) of Kiwi BM25 top300 and dense top300, output top300.
    This differs from M2's top100/whitespace hybrid.
- **Pre-registered contrasts.**
  - *Primary:* fine-tuned hybrid minus zero-shot hybrid on validation (nDCG@10, with
    Recall@100 reported alongside).
  - *Secondary:* fine-tuned dense vs zero-shot dense; fine-tuned dense vs Kiwi BM25;
    fine-tuned hybrid vs Kiwi BM25.
  - Paired group bootstrap, 2,000 draws, seed 1729.

## Integrity checks

- Validation labels are never used in example construction, masking or epoch
  selection. Only fit-query labels enter the loss. Unit tests cover alias exclusion,
  sibling fill, mask semantics and a hand-computed masked InfoNCE value.
- Zero-shot validation100 dense nDCG@10 on MPS is **0.150230**, against **0.150042** for
  the M2 CUDA run on the same 100 IDs, model revision and preprocessing. The difference of
  0.0002 is attributed to device floating-point and tie effects, and is not exact parity.
  The zero-shot MPS value was identical across the smoke and full runs.

## Deviations and engineering notes

- The first smoke attempt ran out of MPS memory: eager attention activations for
  288 passages × 256 tokens. Gradient checkpointing (non-reentrant) was then enabled.
  It recomputes activations and leaves the objective and hyperparameters unchanged.
- The smoke run (64 fit queries, 3 steps) only checks that the pipeline works. Its
  numbers are not results.
- MPS kernels are not guaranteed bitwise deterministic, so a training replay may differ
  slightly. This is reported rather than hidden.
