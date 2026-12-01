"""Request/response models for `/api/kb`."""

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

TemporalStatus = Literal["valid", "not_yet_valid", "expired", "unknown"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RevisionIn(Strict):
    text: str = Field(min_length=1, max_length=200_000)
    valid_from: date | None = Field(
        None, description="date the revision takes effect; null = unknown"
    )
    valid_until: date | None = Field(None, description="explicit end, exclusive")
    published_at: date | None = None
    note: str | None = Field(None, max_length=500)

    @field_validator("text")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be blank")
        return value

    @model_validator(mode="after")
    def interval(self):
        if self.valid_from and self.valid_until and self.valid_until <= self.valid_from:
            raise ValueError("valid_until must be after valid_from")
        return self


class DocumentIn(RevisionIn):
    title: str = Field(min_length=1, max_length=300)


class PassageOut(Strict):
    id: int
    ordinal: int
    text: str


class VersionOut(Strict):
    id: int
    number: int
    valid_from: date | None
    valid_until: date | None
    effective_until: date | None = Field(description="explicit or implied by the next revision")
    published_at: date | None
    ingested_at: datetime
    note: str | None
    status_today: TemporalStatus
    passages: list[PassageOut] | None = None


class DocumentOut(Strict):
    id: int
    title: str
    created_at: datetime
    versions: list[VersionOut]


class EventOut(Strict):
    id: int
    answer_id: int
    document_id: int
    new_version_id: int
    changed_passage_ids: list[int]
    status: Literal["review_required", "reviewed"]
    reason: str
    created_at: datetime
    reviewed_at: datetime | None


class VersionCreated(Strict):
    document: DocumentOut
    version: VersionOut
    change_impact: list[EventOut]


class KbSearchIn(Strict):
    query: str = Field(min_length=1, max_length=500)
    as_of: date | None = Field(None, description="default: today")
    k: int = Field(10, ge=1, le=50)
    include_unknown: bool = True

    @field_validator("query")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must contain non-whitespace characters")
        return value.strip()


class KbHitOut(Strict):
    passage_id: int
    text: str
    score: float
    document_id: int
    title: str
    version_id: int
    version_number: int
    versions_total: int
    valid_from: date | None
    effective_until: date | None
    status: TemporalStatus


class KbSearchOut(Strict):
    query: str
    as_of: date
    retrieval: Literal["lexical", "hybrid"]
    hits: list[KbHitOut]


class AnswerIn(Strict):
    question: str = Field(min_length=1, max_length=1000)
    as_of: date | None = Field(None, description="null = a question about the present")
    answer_text: str | None = Field(None, max_length=20_000)
    passage_ids: list[int] = Field(min_length=1, max_length=20)

    @field_validator("passage_ids")
    @classmethod
    def unique(cls, value: list[int]) -> list[int]:
        if len(set(value)) != len(value):
            raise ValueError("passage_ids must be unique")
        return value


class CitationOut(Strict):
    passage_id: int
    document_id: int
    title: str
    version_id: int
    version_number: int
    text: str
    changed_since: bool = Field(description="cited text absent from the latest revision")


class AnswerOut(Strict):
    id: int
    question: str
    as_of: date | None
    answer_text: str | None
    created_at: datetime
    status: Literal["ok", "review_required"]
    citations: list[CitationOut]
    events: list[EventOut]


class AnswerSummary(Strict):
    id: int
    question: str
    as_of: date | None
    created_at: datetime
    status: Literal["ok", "review_required"]
    citations: int
