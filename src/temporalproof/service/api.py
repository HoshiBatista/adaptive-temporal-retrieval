"""FastAPI application: health, domains, examples, search, passages and research summary.

Models load in a background thread so the process answers health checks immediately;
endpoints that need the engine return 503 until it is ready. Every response carries an
`X-Request-ID`, search responses add a `Server-Timing` header, and all errors share one
JSON shape (`ErrorResponse`).
"""

import logging
import random
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import date
from importlib.metadata import PackageNotFoundError, version

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from temporalproof.service.engine import (
    MethodUnavailable,
    SearchEngine,
    UnknownDomain,
    UnknownQuery,
)
from temporalproof.service.research import load_summary
from temporalproof.service.schemas import (
    DomainInfo,
    ErrorResponse,
    Example,
    Health,
    MethodResult,
    PassageOut,
    ResearchSummary,
    ResultItem,
    SearchRequest,
    SearchResponse,
)
from temporalproof.service.settings import ServiceSettings

log = logging.getLogger("temporalproof.service")
TITLES = {
    "company_policies": "Company Policies",
    "university": "University",
    "terms_of_service": "Terms of Service",
    "law": "Law",
}
ERRORS = {404: "not_found", 409: "conflict", 422: "invalid_request", 503: "not_ready"}

try:
    VERSION = version("temporalproof")
except PackageNotFoundError:  # pragma: no cover - source checkout without install
    VERSION = "0.0.0"


class EngineState:
    """Holds the engine and its loading stage; loading runs at most once."""

    def __init__(self) -> None:
        self.engine: SearchEngine | None = None
        self.status, self.stage = "loading", "starting"
        self._lock = threading.Lock()

    def load(self, factory: Callable[[Callable[[str], None]], SearchEngine]) -> None:
        def progress(stage: str) -> None:
            self.stage = stage
            log.info("engine: %s", stage)

        try:
            engine = factory(progress)
        except Exception as exc:  # surfaced through /api/health, never swallowed silently
            log.exception("engine failed to load")
            self.status, self.stage = "failed", f"{type(exc).__name__}: {exc}"
            return
        with self._lock:
            self.engine, self.status, self.stage = engine, "ready", "ready"

    def require(self) -> SearchEngine:
        if self.engine is None:
            raise HTTPException(503, f"engine is {self.status}: {self.stage}")
        return self.engine


def error(request: Request, status: int, message: str, details=None) -> JSONResponse:
    body = {
        "error": {
            "code": ERRORS.get(status, "error" if status < 500 else "internal_error"),
            "message": message,
            "request_id": getattr(request.state, "request_id", "-"),
            "details": details,
        }
    }
    return JSONResponse(body, status_code=status)


def create_app(
    factory: Callable[[Callable[[str], None]], SearchEngine],
    settings: ServiceSettings | None = None,
    *,
    background: bool = True,
    today: Callable[[], date] = date.today,
) -> FastAPI:
    settings = settings or ServiceSettings()
    state = EngineState()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if background:
            threading.Thread(target=state.load, args=(factory,), daemon=True).start()
        else:
            state.load(factory)
        yield

    app = FastAPI(
        title="TemporalProof",
        version=VERSION,
        summary="Version-aware evidence retrieval over TimelyRAG with the thesis models",
        lifespan=lifespan,
        responses={503: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
    )
    app.state.engine_state = state
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.cors_origins),
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type", "X-Request-ID"],
        )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        incoming = request.headers.get("x-request-id", "")
        request.state.request_id = incoming if 0 < len(incoming) <= 64 else uuid.uuid4().hex
        started = time.perf_counter()
        response = await call_next(request)
        elapsed = (time.perf_counter() - started) * 1000
        response.headers["X-Request-ID"] = request.state.request_id
        log.info(
            "%s %s %d %.1fms id=%s",
            request.method,
            request.url.path,
            response.status_code,
            elapsed,
            request.state.request_id,
        )
        return response

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        return error(request, exc.status_code, str(exc.detail))

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        details = [
            {"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()
        ]
        return error(request, 422, "request validation failed", details)

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception):
        log.exception("unhandled error id=%s", request.state.request_id)
        return error(request, 500, "internal server error")

    @app.get("/api/health", response_model=Health, tags=["service"])
    def health() -> Health:
        models = state.engine.model_info if state.engine else {}
        return Health(status=state.status, stage=state.stage, version=VERSION, models=models)

    @app.get("/api/domains", response_model=list[DomainInfo], tags=["corpus"])
    def domains() -> list[DomainInfo]:
        engine = state.require()
        return [
            DomainInfo(
                name=name,
                title=TITLES.get(name, name),
                passages=len(index.passages),
                queries=len(index.queries),
                methods=engine.available_methods(name),
            )
            for name, index in engine.domains.items()
        ]

    @app.get("/api/domains/{domain}/examples", response_model=list[Example], tags=["corpus"])
    def examples(
        domain: str,
        limit: int = Query(24, ge=1, le=200),
        category: str | None = Query(None, max_length=200),
        seed: int = Query(1729, ge=0),
    ) -> list[Example]:
        """Validation (Company) or transfer queries with labels; never training or test."""
        index = _domain(state.require(), domain)
        pool = [
            q
            for q in index.queries.values()
            if q.partition in ("validation", "transfer")
            and (category is None or q.category == category)
        ]
        pool.sort(key=lambda q: q.query_id)
        random.Random(seed).shuffle(pool)
        return [
            Example(
                query_id=q.query_id,
                query=q.text,
                category=q.category,
                partition=q.partition,
                gold_count=len(q.gold),
            )
            for q in pool[:limit]
        ]

    @app.get("/api/domains/{domain}/passages/{doc_id}", response_model=PassageOut, tags=["corpus"])
    def passage(domain: str, doc_id: int) -> PassageOut:
        index = _domain(state.require(), domain)
        if doc_id not in index.passages:
            raise HTTPException(404, f"passage {doc_id} not found in {domain}")
        p = index.passages[doc_id]
        return PassageOut(doc_id=p.doc_id, text=p.text, title=p.title, inserted=p.inserted)

    @app.post("/api/search", response_model=SearchResponse, tags=["search"])
    def search(body: SearchRequest, response: Response) -> SearchResponse:
        engine = state.require()
        try:
            out = engine.search(body.domain, body.query, body.methods, query_id=body.query_id)
        except UnknownDomain:
            raise HTTPException(404, f"unknown domain {body.domain!r}") from None
        except UnknownQuery:
            raise HTTPException(
                404, f"query {body.query_id} is not a known non-test query"
            ) from None
        except MethodUnavailable as exc:
            raise HTTPException(422, f"methods unavailable in this deployment: {exc}") from None
        index = engine.domains[body.domain]
        results, shown = [], set()
        for method in body.methods:
            ranking = out.rankings[method][: body.k]
            shown |= set(ranking)
            results.append(
                MethodResult(
                    method=method,
                    items=[
                        ResultItem(
                            doc_id=d,
                            rank=i + 1,
                            fast_rank=out.fast_rank.get(d),
                            family_id=out.family_of.get(d),
                            ce_score=out.ce_scores.get(d),
                            gold=None if out.gold is None else d in out.gold,
                        )
                        for i, d in enumerate(ranking)
                    ],
                    metrics=out.metrics.get(method),
                )
            )
        families = [f for f in out.families if shown & set(f.members)]
        shown |= {d for f in families for d in f.members}
        response.headers["Server-Timing"] = ", ".join(
            f"{name};dur={ms}" for name, ms in out.timings_ms.items()
        )
        return SearchResponse(
            query=body.query,
            domain=body.domain,
            results=results,
            passages={
                d: PassageOut(
                    doc_id=d,
                    text=index.passages[d].text,
                    title=index.passages[d].title,
                    inserted=index.passages[d].inserted,
                )
                for d in sorted(shown)
            },
            families=[
                {"family_id": f.family_id, "members": list(f.members), "scored": f.scored}
                for f in families
            ],
            timings_ms=out.timings_ms,
            ce_pairs=len(out.ce_scores),
            gold=None if out.gold is None else sorted(out.gold),
            routing=out.routing,
        )

    if settings.db_url:
        from temporalproof.service.kb.api import build_router
        from temporalproof.service.kb.db import Database
        from temporalproof.service.kb.search import KbSearch

        kb_search = KbSearch(lambda: state.engine.encoder if state.engine else None)
        app.include_router(build_router(Database(settings.db_url), kb_search, today))

    @app.get("/api/research", response_model=ResearchSummary, tags=["research"])
    def research() -> ResearchSummary:
        return load_summary(settings.results_dir)

    return app


def _domain(engine: SearchEngine, name: str):
    try:
        return engine.domain(name)
    except UnknownDomain:
        raise HTTPException(404, f"unknown domain {name!r}") from None


def main() -> None:  # pragma: no cover - process entry point
    import uvicorn

    from temporalproof.service.loader import load_engine

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = ServiceSettings.from_env()
    app = create_app(lambda progress: load_engine(settings, progress), settings)
    uvicorn.run(app, host="0.0.0.0", port=8000, workers=1, proxy_headers=True)
