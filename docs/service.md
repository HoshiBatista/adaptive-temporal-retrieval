# TemporalProof demo service

## Optional adaptive deployment (NC12)

Set `TP_PIPELINE_MANIFEST=configs/experiments/nc12_service_pipeline.json` to load the
frozen Company-only Ridge policy with its exact N1-inner0 encoder/reranker checkpoints.
It requires local ignored data/models referenced by the manifest. Missing/mismatched
weights or corpus/split hashes fail readiness; there is no remote model download.
Without the setting the historical default deployment keeps its five methods.

New methods: `adaptive`, `margin_rule`, `random_route`. Adaptive selects fast or global
fusion100 using pre-CE features and the frozen training threshold. Margin is a simple
training-calibrated rule; random uses a query hash with fixed seed1729/probability.25.
Free-text query insertion is unknown. These are insertion/version proxies, not gold
valid-time inference. The new deployment explicitly uses longest_first CE pair truncation.
Its checkpoints/recipe differ from historical full R2b/R3; do not combine their scores.

`POST /api/search` accepts the new method names. `routing[method]` returns the decision,
score/threshold, policy identity and `required_ce_pairs`. Top-level `ce_pairs` is actual
work for the entire request; methods share CE if several are requested. For latency or
savings comparisons request each method independently. The UI shows the chosen path.
No learned-policy quality/cost superiority is asserted by adding this endpoint.
Protocol and measurement/replay commands: [NC12](nc12_protocol.md).

A local web demo of the thesis retrieval pipeline: FastAPI over the frozen models plus a
React client. It shows how the fast path, VAR-CE, global fusion and full cross-encoder
reranking order the same candidates. Version families are shown with word-level diffs
between revisions. For labelled validation questions the client also shows the gold
passage and nDCG@10.

## Architecture

```text
browser ──► web (nginx, static React build) ──/api──► api (FastAPI, uvicorn, 1 worker)
                                                        │
                                       SearchEngine (service/engine.py)
                                       ├─ Kiwi-BM25 (Rust if installed, else Python)
                                       ├─ E5 + R2b checkpoint → RRF fast path
                                       ├─ trigram version families (τ = 0.5)
                                       └─ CE + R3 checkpoint → VAR-CE / global fusion / full CE
```

- **The same code as the thesis.** The engine calls the research functions:
  - `reciprocal_rank_fusion`;
  - `families_from_pairs`;
  - `var_ce.fused_scores` / `family_rerank`.

  A test checks that the served arms equal `var_components.component_rankings`.
- **Leak guard.** Company test-partition queries are never indexed; examples come only
  from validation (Company) and transfer domains. Training queries are indexed, so metrics
  for them can be requested by ID, but they are never offered as examples.
- **Graceful degradation.**
  - Without the R2b run, only lexical search is offered.
  - Without the R3 run, only lexical search and the fast path are offered.
  - A failed load is reported by `/api/health` with `status: failed` and the error.
- **Startup.** Models load in a background thread. `/api/health` reports the stage, and the
  other engine endpoints answer 503 until the engine is ready. Corpus vectors are cached in
  `artifacts/service_cache/`, keyed by domain, checkpoint hash and corpus hash.
- **Concurrency.** There is one worker, and model inference is serialised by a lock. This
  is a demo, not a load-tested deployment; no throughput or p95 claims are made for it.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | `loading` / `ready` / `failed`, loading stage, model identities |
| GET | `/api/domains` | loaded domains, corpus sizes, methods available in this deployment |
| GET | `/api/domains/{domain}/examples` | labelled non-test questions (`limit`, `category`, `seed`) |
| GET | `/api/domains/{domain}/passages/{doc_id}` | one passage |
| POST | `/api/search` | `{query, domain, methods[], k, query_id?}`; rankings, families, timings |
| GET | `/api/research` | headline thesis numbers from `experiments/results/` |

**Search response:**
- Per-stage timings are returned in the body and in a `Server-Timing` header.
- Every response carries `X-Request-ID`.

**Errors** always have the shape `{"error": {"code", "message", "request_id", "details"}}`:
- 422: validation error (empty query, unknown or duplicate method, `k` outside 1–50, extra
  fields);
- 404: unknown domain, passage or query;
- 503: engine not ready.

The interactive OpenAPI documentation is served at `http://localhost:8000/docs`.

## Knowledge base: your documents, revisions and ChangeImpact (stage 2)

The `/api/kb` routes handle user documents with append-only revisions. They are stored in
SQLite through SQLAlchemy 2, and the Alembic migration is applied on start. The code does
not depend on SQLite, so moving to Postgres is a URL change plus one test run.

| Method | Path | Purpose |
|---|---|---|
| GET / POST | `/api/kb/documents` | list documents / create a document with its first revision |
| GET | `/api/kb/documents/{id}` | timeline: revisions, effective intervals, status today, passages |
| POST | `/api/kb/documents/{id}/versions` | add a revision; the response lists the ChangeImpact events it created |
| POST | `/api/kb/search` | `{query, as_of?, k, include_unknown}`: search among revisions in force on `as_of` |
| GET / POST | `/api/kb/answers` | list answers / save an answer with cited passage IDs |
| GET | `/api/kb/answers/{id}` | answer, citations (with a `changed_since` flag) and events |
| POST | `/api/kb/answers/{id}/review` | mark the answer's events as reviewed |

**Temporal semantics.** These rules live in `temporal/validity.py`, which has no I/O.
- A revision is in force on `[valid_from, valid_until)`.
- If `valid_until` is not given, the revision ends where the next dated revision starts.
- A revision without `valid_from` has **unknown** applicability. Search returns it with
  status `unknown`, or excludes it if the request sets `include_unknown=false`. It is never
  treated as current.
- `published_at` (publication time) is stored separately and is not used as validity.
- Two revisions of one document cannot take effect on the same day (409).

**Passages.** Text is split into paragraphs. Short paragraphs are merged and long ones are
split at sentence ends. The split is deterministic, so an unchanged paragraph keeps its
SHA-256 across revisions.

**ChangeImpact (conservative).** Every citation stores the hash of the passage text at the
time it was saved. A new revision creates a `review_required` event for a saved answer when
both conditions hold:
- **(a)** the revision can apply to the answer's date. Answers without `as_of` are always
  affected. A historical answer dated before the revision takes effect stays historical
  and is not flagged.
- **(b)** at least one cited text is no longer present verbatim in the new revision.

The event means "re-check this answer". It never marks the answer false.

**Retrieval.**
- BM25 over a Unicode word tokenizer, applied only to passages that pass the temporal
  filter.
- When the research engine has loaded E5, BM25 and E5 are fused with RRF (the response
  reports `retrieval: hybrid`).
- The in-memory index is rebuilt after each write.

**Verified.**
- `tests/test_kb.py`:
  - the ROADMAP M5 acceptance scenario: two revisions, distinct evidence as of each date,
    both boundary days checked; only the present-day answer citing the changed paragraph
    is flagged, while the historical answer and the answer citing an unchanged paragraph
    are not;
  - unknown applicability;
  - validation, conflict and not-found cases;
  - hybrid retrieval;
  - the migration matches the models (`compare_metadata` is empty) and downgrades cleanly.
- The same scenario was replayed over real HTTP against the `temporalproof-serve` process.

## Running

### Docker (recommended)

You need the following on the host. They are mounted read-only and never copied into an
image, because the TimelyRAG redistribution terms are unresolved:
- `data/` (archive and split);
- `models/`;
- `artifacts/r2b/full_v3`;
- `artifacts/r3/full_v1`.

```bash
docker compose up --build        # first build downloads base images and dependencies
open http://localhost:8080       # API docs: http://localhost:8000/docs
TP_DOMAINS=company_policies,law docker compose up   # more domains, more startup time
```

On first start, the CPU container encodes the 30,000 Company passages once. This took about
100 s on MPS during development; on CPU it is slower and was not measured. Later starts read
`artifacts/service_cache/`. On linux/amd64 the PyPI torch wheel pulls CUDA libraries, so
the API image is large. On Apple Silicon (linux/arm64) it is CPU-only.

### Without Docker

Use Node 22 for the frontend (the same major as CI and the web image).

```bash
uv sync --frozen --extra service --extra dense --extra korean   # + --extra rust for Rust BM25
TP_DEVICE=mps uv run --frozen temporalproof-serve               # API on :8000
cd web && npm ci && npm run dev                            # client on :5173, proxies /api
```

Environment variables:
- `TP_ARCHIVE`, `TP_SPLIT`, `TP_DOMAINS`, `TP_DEVICE`, `TP_CACHE_DIR`, `TP_RESULTS_DIR`,
  `TP_CORS_ORIGINS`;
- `TP_DB_URL` (default `sqlite:///artifacts/kb/kb.sqlite3`; `none` disables `/api/kb`);
- `TP_R2B_RUN` and `TP_R3_RUN`; the value `none` disables that stage.

## Parity and latency over HTTP (`experiments/service_benchmark.py`, `service_benchmark_v1.json`)

The benchmark sent all 495 Company validation queries to the running server (MPS, local
checkpoints `full_v3` / `full_v1`, Rust BM25).

**Parity with the research runs:**
- **per-query nDCG@10 identical for all 495 queries** for both fast and VAR-CE; means
  0.3407 / 0.3461, equal to `var_ce_validation_v2.json`;
- the fast top-50 is identical to the R2b candidate file in 493/495 queries. The other two
  differ in near-tie order below rank 10, which does not affect nDCG@10.

**Latency.** Client on the same host, 150 queries, single worker with serialised inference:

| Mode | Concurrency | p50 ms | p95 ms | req/s |
|---|---:|---:|---:|---:|
| fast | 1 | 42 | 47 | 23.9 |
| fast | 4 | 165 | 175 | 23.9 |
| fast + VAR-CE | 1 | 160 | 318 | 5.8 |
| fast + VAR-CE | 4 | 675 | 935 | 5.8 |

Throughput does not grow with concurrency because inference is serialised. These are
single-laptop numbers, not an SLO. Ready time with cached corpus vectors: 25 s.

## Verified so far (2026-12-01, Mac M3, MPS, local checkpoints)

- `pytest`: the service engine and API contract tests run on fakes, without models.
- Loader smoke on real data and checkpoints:
  - the service became ready in 124 s, including corpus encoding;
  - 2,553 queries were indexed (train + validation), and the 447 test queries were
    excluded;
  - fast + VAR-CE stages: BM25 (Rust) 3 ms, query encoding 7 ms, dense + RRF 3 ms,
    families 22 ms, CE 159 ms for 17 pairs. Full CE took 1.4 s for 100 pairs on MPS.
- This is historical model/parity evidence from MPS, not a CPU-container latency measurement.

## Build and contract verification (2026-12-05)

The first frontend build exposed missing `web/src/lib`: the Python `.gitignore` rule
`lib/` had also excluded frontend source. A narrow `/web/src/lib/` exception now tracks
the API client, wire types, formatting and bounded word diff; node_modules/dist stay ignored.
Wire types follow `service/schemas.py` and `service/kb/schemas.py`. Changed text/number
highlighting is a presentation aid, not a temporal validity judgment.

The committed `web/package-lock.json` locks dependency versions/integrities. Both local
installs and the image use `npm ci`; a missing lockfile fails CI instead of silently skipping
web checks. Reproduce with Node 22:

```bash
cd web
npm ci
npm run typecheck
npm test
npm run build
```

Verified locally with Node 22.23.5 / npm 10.9.11: typecheck, 21 Vitest tests and production
build. Tests cover request paths/bodies, query ID zero, cancellation, structured and proxy
errors, historical dates/unknown applicability, citation IDs, review POST, lossless revision
diffs (including Korean/whitespace and the timeout fallback) and score formatting.
Two successive builds produced identical SHA-256 for all four dist files, including the
source map, under this environment; this is not a cross-platform bit-reproducibility claim.
Vite reports a 552.59 kB minified JS chunk (177.13 kB gzip); no browser-load benchmark was run.

The Python wheel was built and its API exercised outside the checkout with synthetic data:
health/OpenAPI, SQLite migration, document/revision creation, historical search,
`review_required` and validation-error request IDs. Models, benchmark data and GPU are not
required for this smoke. The project still needs its locked service dependencies installed.

```bash
uv build --wheel --out-dir dist
uv run --frozen python -I experiments/smoke_service_wheel.py --wheel dist/temporalproof-*.whl
```

CI now requires the Python/Rust suite, wheel smoke, web typecheck/tests/build, web image
build, Compose validation, API image build and an offline read-only API-image smoke
(imports, SQLite migration and committed research aggregates). It does not download model
weights or benchmark datasets. Root Docker context allows `src` and committed result
aggregates; raw datasets, checkpoints, caches and user documents are excluded.

Docker Desktop's Linux daemon/WSL integration is unavailable in this local session.
`docker.exe compose ... config --quiet` passed via the Windows CLI. Both images built successfully in [GitHub Actions run 47562080917](https://github.com/HoshiBatista/adaptive-temporal-retrieval/actions/runs/47562080917)
for source `e14fbe5`; all three jobs (python/web/compose) completed successfully.
The API image also passed imports, SQLite migration and aggregate loading with network
disabled and a read-only root filesystem. This checks packaging, not real-model readiness.
No browser E2E run or real-model CPU-container startup/latency is claimed here.
