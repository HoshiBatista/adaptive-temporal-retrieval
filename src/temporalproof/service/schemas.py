"""HTTP request and response models; every boundary is validated and documented."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from temporalproof.service.engine import Method


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ErrorBody(Strict):
    code: str
    message: str
    request_id: str
    details: list[dict] | None = None


class ErrorResponse(Strict):
    error: ErrorBody


class Health(Strict):
    status: Literal["loading", "ready", "failed"]
    stage: str
    version: str
    models: dict[str, str]


class DomainInfo(Strict):
    name: str
    title: str
    passages: int
    queries: int
    methods: list[Method]


class Example(Strict):
    query_id: int
    query: str
    category: str
    partition: str
    gold_count: int


class SearchRequest(Strict):
    query: str = Field(min_length=1, max_length=500)
    domain: str = Field(min_length=1, max_length=40)
    methods: list[Method] = Field(default=["fast", "var_ce"], min_length=1, max_length=8)
    k: int = Field(10, ge=1, le=50)
    query_id: int | None = Field(None, ge=0, description="known non-test query, enables metrics")

    @field_validator("query")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must contain non-whitespace characters")
        return value.strip()

    @field_validator("methods")
    @classmethod
    def unique(cls, value: list[Method]) -> list[Method]:
        if len(set(value)) != len(value):
            raise ValueError("methods must be unique")
        return value


class ResultItem(Strict):
    doc_id: int
    rank: int
    fast_rank: int | None
    family_id: int | None
    ce_score: float | None
    gold: bool | None


class MethodResult(Strict):
    method: Method
    items: list[ResultItem]
    metrics: dict[str, float] | None


class PassageOut(Strict):
    doc_id: int
    text: str
    title: str | None
    inserted: str | None


class FamilyOut(Strict):
    family_id: int
    members: list[int]
    scored: bool


class RouteDecision(Strict):
    deep: bool
    score: float
    threshold: float
    policy_sha256: str
    required_ce_pairs: int = Field(ge=0)


class SearchResponse(Strict):
    query: str
    domain: str
    results: list[MethodResult]
    passages: dict[int, PassageOut]
    families: list[FamilyOut]
    timings_ms: dict[str, float]
    ce_pairs: int
    gold: list[int] | None
    routing: dict[str, RouteDecision] = Field(default_factory=dict)


class ResearchMetric(Strict):
    key: str
    label: str
    value: float | None
    interval: list[float] | None = None
    unit: str = ""
    source: str


class ResearchSummary(Strict):
    metrics: list[ResearchMetric]
    latency_ms: dict[str, dict[str, float]]
    transfer: dict[str, dict[str, float]]
