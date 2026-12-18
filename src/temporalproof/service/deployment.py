"""Frozen JSON-only policy and checkpoint bindings for the optional adaptive service."""

import hashlib
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from temporalproof.routing.adaptive import FEATURE_NAMES
from temporalproof.routing.utility import _predict, feature_values


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)


class LinearPolicy(Strict):
    kind: Literal["linear"]
    feature_names: list[str]
    statistics: list[float]
    indicators: list[int]
    mean: list[float]
    scale: list[float]
    coef: list[float]
    intercept: float
    threshold: float
    margin_threshold: float

    @model_validator(mode="after")
    def dimensions(self):
        n = len(FEATURE_NAMES)
        if self.feature_names != list(FEATURE_NAMES) or len(self.statistics) != n:
            raise ValueError("exact pre-deep feature schema required")
        if len(set(self.indicators)) != len(self.indicators) or any(
            i < 0 or i >= n for i in self.indicators
        ):
            raise ValueError("invalid missing indicators")
        width = n + len(self.indicators)
        if any(len(v) != width for v in (self.mean, self.scale, self.coef)) or any(
            s <= 0 for s in self.scale
        ):
            raise ValueError("invalid linear policy dimensions/scales")
        return self


class FrozenPipeline(Strict):
    version: Literal["nc12_service_v1"]
    encoder_checkpoint: Path
    reranker_checkpoint: Path
    encoder_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    reranker_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    archive_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    split_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    training_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    training_queries: int = Field(gt=0)
    company_training_only: Literal[True]
    query_timestamp: Literal["unknown"]
    pair_truncation: Literal["longest_first"]
    candidate_depth: int = Field(300, ge=2)
    head_depth: int = Field(100, ge=2)
    rrf_offset: int = Field(60, gt=0)
    alpha: float = Field(0.25, ge=0, le=1)
    query_tokens: int = Field(128, ge=1)
    passage_tokens: int = Field(512, ge=1)
    pair_tokens: int = Field(384, ge=1)
    batch_size: int = Field(64, ge=1)
    policy: LinearPolicy

    @model_validator(mode="after")
    def pool(self):
        if self.head_depth > self.candidate_depth:
            raise ValueError("head exceeds candidate pool")
        return self


class FrozenRouter:
    """Only inference-available features enter prediction; labels are never accepted."""

    def __init__(self, policy: LinearPolicy, identity: str):
        self.params = policy.model_dump()
        self.identity = identity

    def decide(self, method: str, query: str, features: dict | None) -> dict:
        if method == "random_route":
            score = int.from_bytes(hashlib.sha256(f"1729:{query}".encode()).digest()[:8]) / 2**64
            threshold, deep = 0.25, score < 0.25
        elif method == "adaptive":
            score = float(_predict(self.params, feature_values([features], FEATURE_NAMES))[0])
            threshold = self.params["threshold"]
            deep = score > threshold
        elif method == "margin_rule":
            score = float(features["hybrid_relative_margin"])
            threshold = self.params["margin_threshold"]
            deep = score < threshold
        else:
            raise ValueError("unknown routing method")
        if not np.isfinite(score):
            raise ValueError("nonfinite policy prediction")
        return {
            "deep": bool(deep),
            "score": score,
            "threshold": threshold,
            "policy_sha256": self.identity,
        }
