"""`/api/kb` routes: documents and revisions, as-of search, saved answers, ChangeImpact."""

from collections.abc import Callable
from datetime import date

from fastapi import APIRouter, HTTPException, status

from temporalproof.service.kb import repository as repo
from temporalproof.service.kb.db import Database
from temporalproof.service.kb.models import AnswerRow, ChangeImpactRow, DocumentRow, VersionRow
from temporalproof.service.kb.schemas import (
    AnswerIn,
    AnswerOut,
    AnswerSummary,
    CitationOut,
    DocumentIn,
    DocumentOut,
    EventOut,
    KbHitOut,
    KbSearchIn,
    KbSearchOut,
    PassageOut,
    RevisionIn,
    VersionCreated,
    VersionOut,
)
from temporalproof.service.kb.search import KbSearch
from temporalproof.temporal.validity import intervals, status_at


def _versions(document: DocumentRow, today: date, with_passages: bool) -> list[VersionOut]:
    spans = {i.key: i for i in intervals(repo.revisions(document))}
    return [
        VersionOut(
            id=v.id,
            number=v.number,
            valid_from=v.valid_from,
            valid_until=v.valid_until,
            effective_until=spans[v.id].end,
            published_at=v.published_at,
            ingested_at=v.ingested_at,
            note=v.note,
            status_today=status_at(spans[v.id], today).value,
            passages=[PassageOut(id=p.id, ordinal=p.ordinal, text=p.text) for p in v.passages]
            if with_passages
            else None,
        )
        for v in document.versions
    ]


def _document(document: DocumentRow, today: date, with_passages: bool = False) -> DocumentOut:
    return DocumentOut(
        id=document.id,
        title=document.title,
        created_at=document.created_at,
        versions=_versions(document, today, with_passages),
    )


def _event(e: ChangeImpactRow) -> EventOut:
    return EventOut.model_validate(e, from_attributes=True)


def _answer(answer: AnswerRow) -> AnswerOut:
    citations = []
    for c in answer.citations:
        version: VersionRow = c.passage.version
        latest = version.document.versions[-1]
        kept = {p.text_sha256 for p in latest.passages}
        citations.append(
            CitationOut(
                passage_id=c.passage_id,
                document_id=c.document_id,
                title=version.document.title,
                version_id=version.id,
                version_number=version.number,
                text=c.passage.text,
                changed_since=c.passage_sha256 not in kept,
            )
        )
    return AnswerOut(
        id=answer.id,
        question=answer.question,
        as_of=answer.as_of,
        answer_text=answer.answer_text,
        created_at=answer.created_at,
        status=repo.answer_status(answer),
        citations=citations,
        events=[_event(e) for e in answer.events],
    )


def build_router(db: Database, search: KbSearch, today: Callable[[], date]) -> APIRouter:
    router = APIRouter(prefix="/api/kb", tags=["knowledge base"])

    def guard(fn):
        try:
            return fn()
        except repo.NotFound as exc:
            raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from None
        except repo.Conflict as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from None

    @router.get("/documents", response_model=list[DocumentOut])
    def documents() -> list[DocumentOut]:
        with db.session() as s:
            return [_document(d, today()) for d in repo.list_documents(s)]

    @router.post("/documents", response_model=VersionCreated, status_code=201)
    def create(body: DocumentIn) -> VersionCreated:
        def run():
            with db.session() as s:
                document, version = repo.create_document(
                    s, **body.model_dump(exclude={"title"}), title=body.title
                )
                doc = _document(repo.get_document(s, document.id), today())
                return VersionCreated(
                    document=doc,
                    version=next(v for v in doc.versions if v.id == version.id),
                    change_impact=[],
                )

        out = guard(run)
        search.invalidate()
        return out

    @router.get("/documents/{document_id}", response_model=DocumentOut)
    def document(document_id: int) -> DocumentOut:
        with db.session() as s:
            return guard(lambda: _document(repo.get_document(s, document_id), today(), True))

    @router.post(
        "/documents/{document_id}/versions", response_model=VersionCreated, status_code=201
    )
    def add_version(document_id: int, body: RevisionIn) -> VersionCreated:
        def run():
            with db.session() as s:
                version, events = repo.add_version(
                    s, repo.get_document(s, document_id), **body.model_dump()
                )
                doc = _document(repo.get_document(s, document_id), today())
                return VersionCreated(
                    document=doc,
                    version=next(v for v in doc.versions if v.id == version.id),
                    change_impact=[_event(e) for e in events],
                )

        out = guard(run)
        search.invalidate()
        return out

    @router.post("/search", response_model=KbSearchOut)
    def kb_search(body: KbSearchIn) -> KbSearchOut:
        as_of = body.as_of or today()
        with db.session() as s:
            hits, mode = search.search(
                s, body.query, as_of=as_of, k=body.k, include_unknown=body.include_unknown
            )
        return KbSearchOut(
            query=body.query,
            as_of=as_of,
            retrieval=mode,
            hits=[
                KbHitOut(
                    passage_id=h.candidate.passage_id,
                    text=h.candidate.text,
                    score=h.score,
                    document_id=h.candidate.document_id,
                    title=h.candidate.title,
                    version_id=h.candidate.version_id,
                    version_number=h.candidate.version_number,
                    versions_total=h.candidate.versions_total,
                    valid_from=h.candidate.interval.start,
                    effective_until=h.candidate.interval.end,
                    status=h.status.value,
                )
                for h in hits
            ],
        )

    @router.post("/answers", response_model=AnswerOut, status_code=201)
    def save(body: AnswerIn) -> AnswerOut:
        def run():
            with db.session() as s:
                answer = repo.save_answer(s, **body.model_dump())
                return _answer(repo.get_answer(s, answer.id))

        return guard(run)

    @router.get("/answers", response_model=list[AnswerSummary])
    def answers() -> list[AnswerSummary]:
        with db.session() as s:
            return [
                AnswerSummary(
                    id=a.id,
                    question=a.question,
                    as_of=a.as_of,
                    created_at=a.created_at,
                    status=repo.answer_status(a),
                    citations=len(a.citations),
                )
                for a in repo.list_answers(s)
            ]

    @router.get("/answers/{answer_id}", response_model=AnswerOut)
    def answer(answer_id: int) -> AnswerOut:
        with db.session() as s:
            return guard(lambda: _answer(repo.get_answer(s, answer_id)))

    @router.post("/answers/{answer_id}/review", response_model=AnswerOut)
    def review(answer_id: int) -> AnswerOut:
        def run():
            with db.session() as s:
                repo.review(s, answer_id)
                return _answer(repo.get_answer(s, answer_id))

        return guard(run)

    return router
