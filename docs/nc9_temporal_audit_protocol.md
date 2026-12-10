# NC9-E — temporal-label audit boundary

Fixed before new dataset content access,2026-12-10. No new model inference.

- TimeQA `wenhuchen/Time-Sensitive-QA` revision
  `38b05989070c1168b2bef3d5a2656afeeba763dc`: inspect ONLY
  `dataset/human_annotated_train.json` (metadata size4064336bytes). Assign audit/development.
  Inspect40deterministically selected records/annotations, export schema and aggregate
  counts without passage/query text. BSD-3-Clause per README/LICENSE; original source
  attribution remains necessary. Other train/dev/test files stay unopened.
- ChunQiuTR `xbdxwyh/ChunQiuTR` revision
  `392d6ec8d62de8256b3b45578f7b4484c22042ce`: metadata/README/LICENSE and deterministic
  evaluator source only for now. No benchmark queries/corpus or model downloads.
  MIT applies to code; source Wikisource rights are separate. Do not equate reign-month
  event keys or interval-overlap supervision with KB valid/transaction-time intervals.

Downloaded code is read-only untrusted data and never executed. Check whether labels
are time-evolving fact spans, QA answers, document qrels, dates, native valid intervals
or event keys. Identify evaluation unit/splits, evidence IDs, ambiguity and corpus
availability. No inferred intervals or automatic new relevance judgments.

Suitable rows can motivate a separate preregistered secondary test; this audit itself
does not establish temporal applicability performance or change the main research task.
If mappings are missing, record the missing evidence rather than claiming completion.
