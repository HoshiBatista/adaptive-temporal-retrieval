# TemporalProof demo service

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

```bash
uv sync --frozen --extra service --extra dense --extra korean   # + --extra rust for Rust BM25
TP_DEVICE=mps uv run --frozen temporalproof-serve               # API on :8000
cd web && npm install && npm run dev                            # client on :5173, proxies /api
```

Environment variables:
- `TP_ARCHIVE`, `TP_SPLIT`, `TP_DOMAINS`, `TP_DEVICE`, `TP_CACHE_DIR`, `TP_RESULTS_DIR`,
  `TP_CORS_ORIGINS`;
- `TP_R2B_RUN` and `TP_R3_RUN`; the value `none` disables that stage.

## Verified so far (2026-12-01, Mac M3, MPS, local checkpoints)

- `pytest`: the service engine and API contract tests run on fakes, without models.
- Loader smoke on real data and checkpoints:
  - the service became ready in 124 s, including corpus encoding;
  - 2,553 queries were indexed (train + validation), and the 447 test queries were
    excluded;
  - fast + VAR-CE stages: BM25 (Rust) 3 ms, query encoding 7 ms, dense + RRF 3 ms,
    families 22 ms, CE 159 ms for 17 pairs. Full CE took 1.4 s for 100 pairs on MPS.
- **Not yet run:** `npm install` / `npm run build` / `vitest`, `docker compose build`, and the
  container on CPU. The web client has no `package-lock.json` until the first install.
