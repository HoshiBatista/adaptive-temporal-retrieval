# R2b — In-domain contrastive fine-tuning of E5-small (train only)

In-domain contrastive fine-tuning of E5-small on train **nearly doubles validation nDCG@10**.
The pre-registered primary contrast compares the fine-tuned hybrid (Kiwi BM25 + fine-tuned
E5, RRF) with the zero-shot hybrid: **0.3407 vs 0.1927, Δ +0.1479 [+0.1271, +0.1699]**, with
240 gains, 36 regressions and 219 unchanged queries. Recall@100 rises from 0.4394 to 0.6519,
Δ +0.2125 [+0.1819, +0.2445]. Validation queries with no positive in the top100 fall to 87
of 495 (17.6%), against 208 (42.0%) for Kiwi BM25. R1 identified candidate generation as the
dominant loss, and this directly reduces it. The previous best development result in the
project was a hybrid nDCG@10 near 0.199.

The protocol and config were committed and pushed before any validation metric existed
(commit `ac9fc5c`). The epoch was selected on internal dev only. Validation was computed
once. The test partition was not loaded for labels.

## Results

Epoch selection on internal dev (190 train queries in 184 groups held out from fitting):

| Epoch | Internal-dev dense nDCG@10 | Mean training loss |
|---:|---:|---:|
| 0 (zero-shot) | 0.1332 | — |
| 1 | 0.2969 | 2.9672 |
| 2 | 0.3159 | 2.0396 |
| **3 (selected)** | **0.3205** | 1.8944 |

Validation (495 queries / 462 groups), means:

| Arm | nDCG@10 | Recall@10 | Recall@100 | Recall@300 |
|---|---:|---:|---:|---:|
| Kiwi BM25 (R2a) | 0.1727 | 0.2352 | 0.3968 | 0.4749 |
| E5 zero-shot dense | 0.1429 | 0.1795 | 0.3624 | 0.4613 |
| E5 zero-shot hybrid | 0.1927 | 0.2428 | 0.4394 | 0.5179 |
| E5 fine-tuned dense | 0.3313 | 0.4202 | **0.6763** | **0.7787** |
| **E5 fine-tuned hybrid** | **0.3407** | 0.4197 | 0.6519 | 0.7490 |

Paired contrasts on validation (group bootstrap 95% intervals):

| Contrast | ΔnDCG@10 | ΔRecall@100 |
|---|---|---|
| **Primary:** fine-tuned hybrid − zero-shot hybrid | **+0.1479 [+0.1271, +0.1699]** | +0.2125 [+0.1819, +0.2445] |
| Fine-tuned dense − zero-shot dense | +0.1884 [+0.1591, +0.2198] | +0.3140 [+0.2777, +0.3495] |
| Fine-tuned dense − Kiwi BM25 | +0.1586 [+0.1312, +0.1881] | +0.2795 [+0.2452, +0.3189] |
| Fine-tuned hybrid − Kiwi BM25 | +0.1679 [+0.1467, +0.1896] | +0.2551 [+0.2243, +0.2895] |

Internal dev shows the same pattern: hybrid +0.1453 [+0.1110, +0.1848]. After fine-tuning,
dense alone has higher Recall@100/300 than the hybrid, while the hybrid keeps a slightly
higher nDCG@10. The lexical arm now helps ordering more than coverage. The hybrid stays the
pre-registered fast path; it was not swapped after seeing validation.

Cost on Apple MPS (development machine, not reference hardware): each training epoch took
about 41–42 min (146 steps). Encoding the full corpus plus 685 queries took 132–170 s.

## Threats to validity

- **In-domain similarity.** The split keeps query templates, near-identical queries
  (Jaccard ≥ 0.9) and exact shared passages in one partition. Non-identical but similar
  policy passages generated for related records can still occur across partitions, and
  a fine-tuned model can exploit this domain regularity. This is legitimate in-domain
  learning, but it is also why **transfer to unseen TimelyRAG domains** is the decisive
  next test.
- **One seed.** Variance across training seeds is not measured yet.
- **Provenance timing.** The summary records commit `0ea21d7`, the HEAD when the run
  ended. The run started from the R2a commit plus the uncommitted R2b code, which was
  committed unchanged as `ac9fc5c` during the run. Later commits only added R3/R4 files.
- Validation was used in earlier milestones for other methods. Here it was scored once,
  after a frozen protocol.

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
