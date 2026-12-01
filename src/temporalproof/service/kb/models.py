"""ORM models. Schema changes require a new Alembic revision in `migrations/versions/`."""

from datetime import date, datetime

from sqlalchemy import (
    JSON,
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class DocumentRow(Base):
    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    title: Mapped[str] = mapped_column(String(300))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    versions: Mapped[list["VersionRow"]] = relationship(
        back_populates="document", order_by="VersionRow.number", cascade="all, delete-orphan"
    )


class VersionRow(Base):
    __tablename__ = "versions"
    __table_args__ = (
        UniqueConstraint("document_id", "number", name="uq_versions_document_number"),
        UniqueConstraint("document_id", "valid_from", name="uq_versions_document_valid_from"),
        CheckConstraint(
            "valid_until IS NULL OR valid_from IS NULL OR valid_until > valid_from",
            name="ck_versions_interval",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    document_id: Mapped[int] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    number: Mapped[int] = mapped_column(Integer)  # 1, 2, ... in ingestion order
    valid_from: Mapped[date | None] = mapped_column(Date)  # event/valid time; None = unknown
    valid_until: Mapped[date | None] = mapped_column(Date)  # explicit end only
    published_at: Mapped[date | None] = mapped_column(Date)  # publication time, kept apart
    ingested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    note: Mapped[str | None] = mapped_column(String(500))
    content_sha256: Mapped[str] = mapped_column(String(64))
    document: Mapped[DocumentRow] = relationship(back_populates="versions")
    passages: Mapped[list["PassageRow"]] = relationship(
        back_populates="version", order_by="PassageRow.ordinal", cascade="all, delete-orphan"
    )


class PassageRow(Base):
    __tablename__ = "passages"
    __table_args__ = (
        UniqueConstraint("version_id", "ordinal", name="uq_passages_version_ordinal"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    version_id: Mapped[int] = mapped_column(
        ForeignKey("versions.id", ondelete="CASCADE"), index=True
    )
    ordinal: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)
    text_sha256: Mapped[str] = mapped_column(String(64), index=True)
    version: Mapped[VersionRow] = relationship(back_populates="passages")


class AnswerRow(Base):
    __tablename__ = "answers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    question: Mapped[str] = mapped_column(String(1000))
    as_of: Mapped[date | None] = mapped_column(Date)  # None = asked about the present
    answer_text: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    citations: Mapped[list["CitationRow"]] = relationship(
        back_populates="answer", cascade="all, delete-orphan"
    )
    events: Mapped[list["ChangeImpactRow"]] = relationship(
        back_populates="answer", order_by="ChangeImpactRow.id", cascade="all, delete-orphan"
    )


class CitationRow(Base):
    __tablename__ = "citations"
    __table_args__ = (
        UniqueConstraint("answer_id", "passage_id", name="uq_citations_answer_passage"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    answer_id: Mapped[int] = mapped_column(ForeignKey("answers.id", ondelete="CASCADE"), index=True)
    passage_id: Mapped[int] = mapped_column(ForeignKey("passages.id"), index=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id"), index=True)
    version_id: Mapped[int] = mapped_column(ForeignKey("versions.id"))
    passage_sha256: Mapped[str] = mapped_column(String(64))  # snapshot at citation time
    answer: Mapped[AnswerRow] = relationship(back_populates="citations")
    passage: Mapped[PassageRow] = relationship()


class ChangeImpactRow(Base):
    __tablename__ = "change_impact_events"
    __table_args__ = (
        CheckConstraint("status IN ('review_required', 'reviewed')", name="ck_events_status"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    answer_id: Mapped[int] = mapped_column(ForeignKey("answers.id", ondelete="CASCADE"), index=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id"))
    new_version_id: Mapped[int] = mapped_column(ForeignKey("versions.id"))
    changed_passage_ids: Mapped[list[int]] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(20), default="review_required")
    reason: Mapped[str] = mapped_column(String(300))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    answer: Mapped[AnswerRow] = relationship(back_populates="events")
