# NC10 progress

2026-12-18: stream-ranked SQLite search, exact cutoff ties, query deadline and incremental
cache implemented. Two CPU contract tests pass. Runtime-only real history pilot:
3/3queries hit the5second SQL deadline. No speedup or external quality claim.
The original external attempt is not resumed automatically on this failed preflight.

BM25S alternative preflight then succeeded: full356493document history index built
in72.24s, peak RSS~5.91GiB; three queries .026s. Different scoring/tokenization is
explicitly declared in NC10 protocol; no equivalent-SQLite or quality claim.
CUDA semantic/risk diagnostic completed: four corrected intervals include0, no
established superiority. See nc10_router_report.md.15temporal/KB software contracts
pass; published native valid-time performance remains pending suitable labels.
Thesis results/conclusion/defense QA now incorporate verified NC9 controls.

External execution uses a new root, bounded index subprocesses, memory-mapped indexes,
per-query sparse cache and4096document embedding checkpoints with input/weight hashes.
Successful domains and pooled result get separate automatic local commits; publication
stops on unrelated staged work. Runtime status under artifacts/nc10_external_v1.

Next external gate: evaluate an existing sparse backend with a declared scoring/tokenizer
policy, measured memory/build/query time and a bounded representative pilot. Dense/CE
stages remain CUDA; metadata/metric tests run CPU. Full confirmation remains pending.
