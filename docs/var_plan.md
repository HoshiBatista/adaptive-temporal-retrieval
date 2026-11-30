# VAR — Version-Aware Retrieval: development plan

**Decision (2026-11-30):** T1 transfer and the final test447 run are **paused** before
either started. Both protocols stay frozen for pipeline v1 (R2b/R3/R4) and nothing is
removed from them. A new method, VAR, is developed on train data first. Then a single
combined pre-registration evaluates v1 and VAR together, once, on the transfer domains
and on test447. No transfer or test outcome is observed before that freeze. R4 and the
R2b-A ablations still run, since they use train/validation only.

## Motivation from measured evidence

- R1: two separable gaps, candidate generation and version selection (pool BM25 0.712
  versus the 0.979 ceiling). R2b closed much of the first gap (Recall@100 0.65).
- R3 internal dev: the fine-tuned CE (0.223) still trails the fast path (0.317). It
  discards the fast signal and was trained on Kiwi negatives.
- Explicit date overlap helped version selection a little but significantly (R1:
  +0.0147). Insertion time does not help.

## Components

| ID | Component | Targets | Cost |
|---|---|---|---|
| V0 | Date normalization: Korean date expressions mapped to one canonical form in queries and passages, before tokenization and encoding | both gaps | very low |
| V1 | CE–fast score fusion `α·z(CE) + (1−α)·z(fast)`, α selected on train data | deep path | low |
| V2 | Date-counterfactual hard negatives: positives with perturbed dates or durations as extra negatives in R2b training | version selection in the encoder | one R2b run, about 2 h on MPS |
| V3 | Version families + as-of selector: label-free clustering of candidates into near-duplicate families, then a learned selector that picks the version inside each family from date relations to the query anchor | version selection | low at inference |
| V4 | Seed robustness: R2b with 2 more seeds | evidence strength | about 2 h × 2 on MPS |

## Data discipline

- **Fitting.** The V3 selector trains on the **record-local pools of fit queries**
  (`docs_ko`, published train labels). Its features avoid the fine-tuned encoder's scores,
  which are inflated on its own training queries. They use date relations, numeric and
  duration agreement, Kiwi BM25 and zero-shot E5 similarity. V2 uses fit queries only.
- **Selection.** Internal dev (190 queries) has already been used three times: the R2b
  epoch, the R3 epoch and the router fit. VAR therefore makes design choices with grouped
  5-fold cross-validation over fit queries wherever it can. Internal dev serves only as a
  final development check.
- **Validation** is scored once per frozen VAR configuration.
- **Held-out data:** transfer domains and test447 are opened once, in the combined frozen
  evaluation of v1 and VAR.

## Order of work

1. V0 and V1. These are cheap, give fast signals and need no MPS training. V1 needs CE
   logits for train queries.
2. V3, the core of the method: family clustering diagnostics on train (family purity
   against record membership), then the selector with cross-validation.
3. V2 and V4 when MPS is free after the night queue.
4. Combined pre-registration, then the T1-style transfer and the final test.
