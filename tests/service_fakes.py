"""Deterministic fakes for service tests: tiny corpus, hash encoder, length reranker."""

import hashlib

import numpy as np

from temporalproof.service.engine import DomainIndex, EngineConfig, Passage, Query, SearchEngine

BASE = "회사 휴가 정책 연차 일수 규정 적용 기준 "
TEXTS = {
    1: BASE + "2021년 1월 1일 시행 15일",
    2: BASE + "2022년 6월 1일 시행 18일",
    3: BASE + "2023년 1월 1일 시행 20일",
    4: "출장비 지급 기준과 정산 절차 안내 숙박비 교통비",
    5: "보안 서약서 제출 의무 및 위반 시 징계 절차",
    6: "재택근무 신청 절차 및 승인 기준 장비 지원",
}


class WordLexical:
    def __init__(self, passages):
        self.texts = [passages[d].text for d in sorted(passages)]

    def scores(self, query: str) -> np.ndarray:
        words = set(query.split())
        return np.array([float(len(words & set(t.split()))) for t in self.texts])


class HashEncoder:
    def encode_query(self, text: str) -> np.ndarray:
        return embed(text)


class LengthReranker:
    """Prefers passages that share the query's digits; records how many pairs it scored."""

    def __init__(self):
        self.pairs = 0

    def score(self, query, passages):
        self.pairs += len(passages)
        digits = {c for c in query if c.isdigit()}
        return np.array([float(len(digits & set(p))) + len(p) / 1000 for p in passages])


def embed(text: str) -> np.ndarray:
    vector = np.zeros(16)
    for word in text.split():
        vector[int(hashlib.sha256(word.encode()).hexdigest(), 16) % 16] += 1
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector


def make_engine(*, dense: bool = True, rerank: bool = True) -> SearchEngine:
    passages = {d: Passage(d, t, f"정책 {d}", "2024-01-01 00:00:00") for d, t in TEXTS.items()}
    queries = {
        10: Query(
            10,
            "2022년 6월 연차 일수",
            "Policies with multiple versions",
            frozenset({2}),
            "validation",
        ),
        11: Query(11, "출장비 정산", "Exemptions", frozenset({4}), "train"),
    }
    vectors = np.stack([embed(TEXTS[d]) for d in sorted(TEXTS)]) if dense else None
    index = DomainIndex("company_policies", passages, queries, WordLexical(passages), vectors)
    return SearchEngine(
        {"company_policies": index},
        encoder=HashEncoder() if dense else None,
        reranker=LengthReranker() if rerank else None,
        config=EngineConfig(depth=6, head_depth=6, touch_top=3),
        model_info={"lexical": "fake"},
    )
