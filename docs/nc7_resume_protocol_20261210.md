# NC7 continuation — 2026-12-10

User explicitly requested resuming the interrupted experiment. This revokes the earlier
stop instruction for this NC7 continuation only. Original protocol, splits, model
hyperparameters, family correction and all7completed pairs remain unchanged.

- Validate all7completed pairs against committed interrupted inventory, plus the first
  block's completed evaluation hashes. Preserve originals and interrupted attempt.
- Original `src/temporalproof` snapshot must still equal the interrupted snapshot.
  New continuation logic lives only in a separately committed experiment driver.
- The interrupted outer2/inner2 E5 final3epoch checkpoint is hash-bound in the committed
  inventory. Recover its3epoch records from the original log and verify fold/config.
  Copy these exact E5 weights into a new attempt; recompute frozen dense/RRF/features.
- CE optimizer/weights were not checkpointed at interruption. Restart that CE only
  from the SAME pinned base/seed for both original2epochs, using the original fit_model.
  Do not continue from an invented optimizer state or select a partial epoch.
- Then run missing outer2/inner3 E5+CE and outer2/outer E5+CE from original base
  initializers. Fit the original6budget models on complete inner OOF only, freeze them
  and serialize outer decisions before CE, exactly as original NC7.
- New ignored root `artifacts/nc7_resume_20261210_v1`. Reused inner0/1 and lexical cache
  are read-only symlink references to verified old artifacts; old files are not changed.
  The outer2 config changes ONLY artifact root. Original plan/hash/query boundaries stay
  identical. First block's existing evaluation is reused without retraining/re-evaluation.
- After3successful remaining pair jobs and outer2 evaluation, pool BOTH original outer
  blocks under the unchanged four primary98.75% development contrasts. Record original
  interruption, reused hashes and continuation provenance; do not disguise the pause.
- Administrative wall-clock continuation budget75minutes, expected about1hour. The
  original interrupted4hour session is historical, not silently reopened. This new
  limit follows the explicit request to finish the remaining work, with no added models
  or HPO. Timeout/failure/drift retains partial files and forbids completed aggregate.
- No validation/test447/transfer/TEMPO inference, downloads, tuning based on already
  observed first-block results, or selective-K latency claims. Same historically exposed
  train data; procedural holdouts, not new independent confirmation.

Before GPU execution commit this addendum/driver; preserve all previous manifests.
Source/protocol/driver/config hashes guarded during continuation. No competing GPU job.
Automatic full export uses the original planned aggregate/report filenames only if absent.

```
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
.venv/bin/python -u experiments/resume_nc7_20261210.py
```
