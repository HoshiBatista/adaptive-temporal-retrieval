# NC10 — authorized follow-ups,2026-12-18

User authorized all six recommendations and commits after meaningful completed points.
No FC/test447 rerun. Earlier interrupted external attempt remains immutable.

1. Sparse infrastructure: compare rank streaming with original score/rowID ordering,
   retain ALL cutoff ties, bound SQL execution and persist per-query provenance/results.
   Runtime-only pilot on first3history queries,5seconds each, no relevance metrics.
   Failure is retained; no full run until a representative resource pilot passes.
2. External confirmation: original full-corpus contrast family remains pending. A new
   backend requires explicit tokenizer/scoring disclosure and a new source manifest;
   no silent substitution or selection by external quality. Neural stages use CUDA.
3/4. Semantic routing and harm objective: use SAME NC9 fixed E5 checkpoint trained
   on1241queries, encode409excluded queries only; no extra encoder at deployment assumed.
   Same275/134query group split as NC9, previously observed development, not new final.
   PCA32 fitted on router training embeddings ONLY. Median imputation+indicators and
   StandardScaler+Ridge(alpha1) fitted on training only. Four policies cross manual/full
   vs manual+semantic features with mean gain vs mean(gain+min(gain,0)) targets across
   three frozen CE seeds. Strict predicted utility>0, no HPO or score calibration.
   Four contrasts: semantic-minus-manual for each target; risk-minus-gain for each
   feature set.2000group bootstrap/seed1729, family4/98.75%CI. Report quality, route
   fraction, same-rate random expectation, fraction losing>.05nDCG vs fast. This is
   descriptive harm evaluation, no guaranteed safety/equal-ms or novelty claim.
5. Historical applicability: keep published-label gap explicit. Existing KB temporal
   contracts may validate software behavior but do not become benchmark labels.
6. Integrate NC7–NC9 findings/status into thesis and defense; retain earlier numerical
   evidence and explain conditional scope and incomplete external evaluation.

No new large downloads/paid APIs. Query encoding: one cached E5, CUDA FP32/eager,
max128/batch64, same pinned tokenizer. Save embeddings outside Git, SHA256 in export.
Commit this protocol/code before GPU. Encoding/diagnostic hard job cap5minutes.

## External execution amendment, before any new quality outcomes

BM25S0.3.17/PyStemmer3.2.1 variant: Lucene formula k1=1.2,b=.75, English stopwords,
English Snowball stemming. This differs from SQLite Porter/unicode61 and is NOT an
equivalent reproduction. Same audited1101queries/1097groups, frozen neural models and
three contrast families; no final-score selection. Exact ties resolved by document index.
Indexing isolated in a CPU subprocess,10GiB virtual-memory cap,600second deadline.
Neural models sequential CUDA. New artifact root nc10_external_v1; original interrupted
run immutable. Complete domain summaries reusable only after all stored hashes validate.
Per-domain execution cap1hour. Full export only after three successful domains.
Passage encoding runs in4096document chunks, length-sorted/batch64 within each chunk;
this batch layout is declared for both encoders. Chunk caches bind input/weights/token
length/batch and output SHA256. Cached query scores/complete domains are reusable;
partial domain directories are archived before explicit --resume, never overwritten.
Successful domain numeric exports and final pooled export receive individual local
commits with an empty-index/main-branch guard. No other user files are staged.
First attempt query encoding failed a provenance check after saving embeddings; no
quality output produced. Corrected teacher source binding to NC9 frozen manifest and
restarted in a separate v2artifact root, preserving first attempt. No parameter selection.
