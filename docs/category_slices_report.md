# CAT — Per-category slices of the main gains

Descriptive slices of Company **validation** (495 queries, Mac MPS runs) by TimelyRAG
question type. Raw category strings, including Korean, Japanese and misspelled variants,
are mapped to six canonical types by fixed keyword rules (`evaluation/category_slices.py`).
Intervals are paired split-group bootstraps (2,000 draws, seed 1729). There is no
correction across categories.

| Question type | n | R2b: zero-shot → fine-tuned hybrid | Δ nDCG@10 [95%] | Relative | VAR-CE − fast [95%] |
|---|---:|---|---|---:|---|
| Implicit time context | 100 | 0.177 → 0.321 | +0.145 [+0.101, +0.193] | +82% | +0.0060 [-0.0020, +0.0156] |
| Exemptions | 80 | 0.223 → 0.384 | +0.161 [+0.111, +0.212] | +72% | +0.0089 [-0.0011, +0.0226] |
| Multiple versions | 77 | 0.143 → 0.325 | +0.182 [+0.123, +0.242] | +127% | +0.0062 [-0.0060, +0.0202] |
| Emergency / temporary | 86 | 0.279 → 0.391 | +0.113 [+0.068, +0.158] | +40% | +0.0046 [-0.0034, +0.0139] |
| Historical | 83 | 0.159 → 0.296 | +0.137 [+0.084, +0.192] | +86% | +0.0021 [-0.0119, +0.0169] |
| Content / name changes | 69 | 0.170 → 0.327 | +0.157 [+0.102, +0.218] | +92% | +0.0049 [-0.0041, +0.0149] |
| **All** | 495 | 0.193 → 0.341 | +0.148 [+0.127, +0.170] | +77% | +0.0055 [+0.0011, +0.0099] |

## Reading

- **Fine-tuning helps every question type significantly.** Every category's interval lies
  well above zero, so the gain is not confined to one kind of question.
- **The largest relative gains are on the version-centric types:** *multiple versions*
  (+127%, from the lowest starting point, 0.143) and *content/name changes* (+92%). The
  smallest is *emergency/temporary* (+40%), which started highest. This matches the
  ablation finding that **sibling-version negatives** are the essential ingredient
  (CUDA A1: −0.054 without them). Category intervals overlap, so this is supporting
  evidence, not a separate test of a temporal effect.
- **VAR-CE is positive in all six types** but significant in none (about 70–100 queries
  each). This is consistent with a small uniform effect (see `var_meta_report.md`).

## Pending

The same slices for the CUDA transfer domains and CUDA validation need the per-query files
that exist only on the CUDA machine. Commands are in `final_cuda_runbook_ru.md`, step 1.
The FC final comparison also reports category slices for each job.
