"""Knowledge-base use cases on a SQLAlchemy session: ingestion, answers and ChangeImpact.

ChangeImpact is a conservative dependency check, not a correctness judgement: when a new
revision of a document arrives, every saved answer that cites a passage of that document
gets a `review_required` event if (a) the new revision can apply to the answer's date
(`temporal.validity.affects`) and (b) at least one cited passage text no longer appears
verbatim in the new revision. Nothing is ever marked false automatically.
"""

from collections.abc import Sequence
from datetime import UTC, date, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from temporalproof.service.kb.chunking import normalise, sha256_text, split_passages
from temporalproof.service.kb.models import (
    AnswerRow,
    ChangeImpactRow,
    CitationRow,
    DocumentRow,
    PassageRow,
    VersionRow,
)
from temporalproof.temporal.validity import Revision, affects, intervals


class NotFound(LookupError):
    pass


class Conflict(ValueError):
    pass


def now() -> datetime:
    return datetime.now(UTC)


def revisions(document: DocumentRow) -> list[Revision]:
    return [Revision(v.id, v.valid_from, v.valid_until) for v in document.versions]


def _check_intervals(document: DocumentRow, candidate: Revision) -> None:
    try:
        intervals([*revisions(document), candidate])
    except ValueError as exc:
        raise Conflict(str(exc)) from None


def create_document(
    session: Session,
    *,
    title: str,
    text: str,
    valid_from: date | None,
    valid_until: date | None = None,
    published_at: date | None = None,
    note: str | None = None,
) -> tuple[DocumentRow, VersionRow]:
    document = DocumentRow(title=title.strip(), created_at=now())
    session.add(document)
    version, _ = add_version(
        session,
        document,
        text=text,
        valid_from=valid_from,
        valid_until=valid_until,
        published_at=published_at,
        note=note,
    )
    return document, version


def get_document(session: Session, document_id: int) -> DocumentRow:
    document = session.get(
        DocumentRow,
        document_id,
        options=[selectinload(DocumentRow.versions).selectinload(VersionRow.passages)],
    )
    if document is None:
        raise NotFound(f"document {document_id} not found")
    return document


def list_documents(session: Session) -> list[DocumentRow]:
    return list(
        session.scalars(
            select(DocumentRow).options(selectinload(DocumentRow.versions)).order_by(DocumentRow.id)
        )
    )


def add_version(
    session: Session,
    document: DocumentRow,
    *,
    text: str,
    valid_from: date | None,
    valid_until: date | None = None,
    published_at: date | None = None,
    note: str | None = None,
) -> tuple[VersionRow, list[ChangeImpactRow]]:
    body = normalise(text)
    if not body:
        raise Conflict("revision text is empty")
    _check_intervals(document, Revision(-1, valid_from, valid_until))
    version = VersionRow(
        number=len(document.versions) + 1,
        valid_from=valid_from,
        valid_until=valid_until,
        published_at=published_at,
        ingested_at=now(),
        note=note,
        content_sha256=sha256_text(body),
        passages=[
            PassageRow(ordinal=i, text=p, text_sha256=sha256_text(p))
            for i, p in enumerate(split_passages(body))
        ],
    )
    document.versions.append(version)
    session.flush()
    events = _change_impact(session, document, version) if version.number > 1 else []
    return version, events


def _change_impact(
    session: Session, document: DocumentRow, version: VersionRow
) -> list[ChangeImpactRow]:
    kept = {p.text_sha256 for p in version.passages}
    citations = session.scalars(
        select(CitationRow)
        .where(CitationRow.document_id == document.id)
        .options(selectinload(CitationRow.answer))
    ).all()
    by_answer: dict[int, list[CitationRow]] = {}
    for c in citations:
        by_answer.setdefault(c.answer_id, []).append(c)
    events = []
    for cited in by_answer.values():
        answer = cited[0].answer
        if not affects(version.valid_from, answer.as_of):
            continue
        changed = sorted(c.passage_id for c in cited if c.passage_sha256 not in kept)
        if not changed:
            continue
        event = ChangeImpactRow(
            answer_id=answer.id,
            document_id=document.id,
            new_version_id=version.id,
            changed_passage_ids=changed,
            status="review_required",
            reason=(
                f"«{document.title}», редакция {version.number}: "
                f"{len(changed)} из {len(cited)} процитированных фрагментов изменились"
            ),
            created_at=now(),
        )
        session.add(event)
        events.append(event)
    session.flush()
    return events


def save_answer(
    session: Session,
    *,
    question: str,
    as_of: date | None,
    answer_text: str | None,
    passage_ids: Sequence[int],
) -> AnswerRow:
    passages = session.scalars(
        select(PassageRow)
        .where(PassageRow.id.in_(passage_ids))
        .options(selectinload(PassageRow.version))
    ).all()
    missing = set(passage_ids) - {p.id for p in passages}
    if missing:
        raise NotFound(f"passages not found: {sorted(missing)}")
    answer = AnswerRow(
        question=question.strip(),
        as_of=as_of,
        answer_text=answer_text,
        created_at=now(),
        citations=[
            CitationRow(
                passage_id=p.id,
                document_id=p.version.document_id,
                version_id=p.version_id,
                passage_sha256=p.text_sha256,
            )
            for p in passages
        ],
    )
    session.add(answer)
    session.flush()
    return answer


def get_answer(session: Session, answer_id: int) -> AnswerRow:
    answer = session.get(
        AnswerRow,
        answer_id,
        options=[
            selectinload(AnswerRow.citations)
            .selectinload(CitationRow.passage)
            .selectinload(PassageRow.version)
            .selectinload(VersionRow.document),
            selectinload(AnswerRow.events),
        ],
    )
    if answer is None:
        raise NotFound(f"answer {answer_id} not found")
    return answer


def list_answers(session: Session) -> list[AnswerRow]:
    return list(
        session.scalars(
            select(AnswerRow)
            .options(selectinload(AnswerRow.events), selectinload(AnswerRow.citations))
            .order_by(AnswerRow.id.desc())
        )
    )


def review(session: Session, answer_id: int) -> AnswerRow:
    answer = get_answer(session, answer_id)
    stamp = now()
    for event in answer.events:
        if event.status == "review_required":
            event.status, event.reviewed_at = "reviewed", stamp
    session.flush()
    return answer


def answer_status(answer: AnswerRow) -> str:
    return "review_required" if any(e.status == "review_required" for e in answer.events) else "ok"
