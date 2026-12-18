"""Search engine over one or more domain indexes, independent of how models are loaded.

Ranking reuses the research functions unchanged: RRF for the fast path, trigram version
families, and `var_ce.fused_scores` / `family_rerank` for VAR-CE, so a served ranking equals
the ranking measured in the thesis for the same models. Models are injected through small
protocols; tests use deterministic fakes. Test-partition queries are never indexed.
"""

import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np

from temporalproof.data.timelyqa import Document
from temporalproof.evaluation.error_decomposition import char_trigrams
from temporalproof.evaluation.metrics import ndcg_at_k, recall_at_k
from temporalproof.evaluation.var_ce import families_to_score, family_rerank, fused_scores
from temporalproof.retrieval.bm25 import Hit
from temporalproof.retrieval.fusion import reciprocal_rank_fusion
from temporalproof.retrieval.version_families import families_from_pairs, pair_similarities
from temporalproof.routing.adaptive import feature_row, version_features
from temporalproof.routing.features import extract_features

Method = Literal[
    "lexical",
    "fast",
    "var_ce",
    "global_fused",
    "full_ce",
    "adaptive",
    "margin_rule",
    "random_route",
]
ROUTED_METHODS = frozenset({"adaptive", "margin_rule", "random_route"})
METHODS: tuple[Method, ...] = (
    "lexical",
    "fast",
    "var_ce",
    "global_fused",
    "full_ce",
    "adaptive",
    "margin_rule",
    "random_route",
)
DENSE_METHODS = frozenset({"fast", "var_ce", "global_fused", "full_ce"}) | ROUTED_METHODS
CE_METHODS = frozenset({"var_ce", "global_fused", "full_ce"})
HEAD_CE_METHODS = frozenset({"global_fused", "full_ce"})  # need CE for the whole head


class Lexical(Protocol):
    def scores(self, query: str) -> np.ndarray:
        """BM25 scores aligned with the domain's ID-sorted `doc_ids`."""


class QueryEncoder(Protocol):
    def encode_query(self, text: str) -> np.ndarray:
        """L2-normalised query vector."""


class Reranker(Protocol):
    def score(self, query: str, passages: Sequence[str]) -> np.ndarray:
        """One relevance logit per passage, higher is better."""


@dataclass(frozen=True)
class Passage:
    doc_id: int
    text: str
    title: str | None = None
    inserted: str | None = None


@dataclass(frozen=True)
class Query:
    query_id: int
    text: str
    category: str
    gold: frozenset[int]
    partition: str  # "train" | "validation" | "transfer"; test queries are never indexed


@dataclass
class DomainIndex:
    name: str
    passages: Mapping[int, Passage]
    queries: Mapping[int, Query]
    lexical: Lexical
    vectors: np.ndarray | None = None  # rows aligned with doc_ids
    doc_ids: np.ndarray = field(init=False)
    _grams: dict[int, frozenset[str]] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self.doc_ids = np.array(sorted(self.passages), dtype=np.int64)
        if any(q.partition == "test" for q in self.queries.values()):
            raise ValueError("test-partition queries must not be indexed")
        if self.vectors is not None and self.vectors.shape[0] != len(self.doc_ids):
            raise ValueError("corpus vectors must align with sorted passage IDs")

    def trigrams(self, doc_id: int) -> frozenset[str]:
        if doc_id not in self._grams:
            self._grams[doc_id] = char_trigrams(self.passages[doc_id].text)
        return self._grams[doc_id]


@dataclass(frozen=True)
class EngineConfig:
    depth: int = 300
    rrf_offset: int = 60
    head_depth: int = 100
    tau: float = 0.5
    alpha: float = 0.25
    touch_top: int = 10
    min_family_size: int = 2


@dataclass(frozen=True)
class Family:
    family_id: int
    members: tuple[int, ...]  # fast order
    scored: bool  # touches the top-k and is reranked by VAR-CE


@dataclass
class SearchOutcome:
    rankings: dict[str, list[int]]
    fast_rank: dict[int, int]
    families: list[Family]
    family_of: dict[int, int]
    ce_scores: dict[int, float]
    timings_ms: dict[str, float]
    gold: frozenset[int] | None
    metrics: dict[str, dict[str, float]]
    routing: dict[str, dict] = field(default_factory=dict)


class UnknownDomain(KeyError):
    pass


class UnknownQuery(KeyError):
    pass


class MethodUnavailable(ValueError):
    pass


def ranked(scores: np.ndarray, doc_ids: np.ndarray, depth: int) -> list[Hit]:
    order = np.lexsort((doc_ids, -scores))[:depth]
    return [Hit(int(doc_ids[i]), float(scores[i])) for i in order]


def version_families(
    head: Sequence[int], grams: Callable[[int], frozenset[str]], tau: float
) -> list[int]:
    return families_from_pairs(len(head), pair_similarities([grams(d) for d in head]), tau)


def rerank_head(
    head: Sequence[int],
    labels: Sequence[int],
    ce: Mapping[int, float],
    methods: Iterable[str],
    config: EngineConfig,
) -> dict[str, list[int]]:
    """CE-based arms over the head; `ce` must cover what each requested arm needs."""
    out: dict[str, list[int]] = {}
    position = {d: i for i, d in enumerate(head)}
    methods = set(methods)
    if "var_ce" in methods:
        selected = families_to_score(labels, config.touch_top, config.min_family_size)
        members = {d: float(ce[d]) for d, lab in zip(head, labels, strict=True) if lab in selected}
        out["var_ce"] = family_rerank(
            head, labels, selected, fused_scores(head, labels, members, config.alpha)
        )
    if "global_fused" in methods:
        fused = fused_scores(head, [0] * len(head), dict(ce), config.alpha)
        out["global_fused"] = sorted(head, key=lambda d: (-fused[d], position[d]))
    if "full_ce" in methods:
        out["full_ce"] = sorted(head, key=lambda d: (-ce[d], position[d]))
    return out


class SearchEngine:
    """Thread-safe facade; one lock serialises model inference (single-worker service)."""

    def __init__(
        self,
        domains: Mapping[str, DomainIndex],
        *,
        encoder: QueryEncoder | None,
        reranker: Reranker | None,
        config: EngineConfig | None = None,
        model_info: Mapping[str, str] | None = None,
        router=None,
    ) -> None:
        self.domains = dict(domains)
        self.encoder, self.reranker = encoder, reranker
        self.config = config or EngineConfig()
        self.model_info = dict(model_info or {})
        self.router = router
        self._lock = threading.Lock()

    def available_methods(self, domain: str) -> list[str]:
        index = self.domain(domain)
        dense = self.encoder is not None and index.vectors is not None
        return [
            m
            for m in METHODS
            if m == "lexical" or (dense and (m not in CE_METHODS or self.reranker is not None))
            if m not in ROUTED_METHODS
            or (self.router is not None and self.reranker is not None and len(index.passages) >= 2)
        ]

    def domain(self, name: str) -> DomainIndex:
        try:
            return self.domains[name]
        except KeyError:
            raise UnknownDomain(name) from None

    def search(
        self,
        domain: str,
        query: str,
        methods: Sequence[str],
        *,
        query_id: int | None = None,
    ) -> SearchOutcome:
        index = self.domain(domain)
        missing = set(methods) - set(self.available_methods(domain))
        if missing:
            raise MethodUnavailable(sorted(missing))
        gold = None
        if query_id is not None:
            if query_id not in index.queries:
                raise UnknownQuery(query_id)
            known = index.queries[query_id]
            gold = known.gold if known.text.strip() == query.strip() else None
        with self._lock:
            return self._search(index, query, list(dict.fromkeys(methods)), gold)

    def _search(self, index: DomainIndex, query: str, methods: list[str], gold) -> SearchOutcome:
        cfg, timings = self.config, {}

        def timed(name: str, start: float) -> None:
            timings[name] = round((time.perf_counter() - start) * 1000, 2)

        start = time.perf_counter()
        lexical = ranked(index.lexical.scores(query), index.doc_ids, cfg.depth)
        timed("lexical", start)
        rankings = {"lexical": [h.doc_id for h in lexical]}
        fast: list[int] = rankings["lexical"]
        if DENSE_METHODS & set(methods):
            start = time.perf_counter()
            vector = self.encoder.encode_query(query)
            timed("query_encoding", start)
            start = time.perf_counter()
            dense = ranked(index.vectors @ vector, index.doc_ids, cfg.depth)
            hybrid = reciprocal_rank_fusion([lexical, dense], cfg.depth, cfg.rrf_offset)
            fast = [h.doc_id for h in hybrid]
            timed("dense_and_fusion", start)
            rankings["fast"] = fast
        head, tail = fast[: cfg.head_depth], fast[cfg.head_depth :]

        routing = {}
        routed = ROUTED_METHODS & set(methods)
        if routed:
            start = time.perf_counter()
            features = None
            if routed - {"random_route"}:
                # Query insertion is deliberately unknown for free-text HTTP queries.
                # Query IDs, relevance judgments and CE outputs never enter this call.
                documents = {
                    h.doc_id: Document(
                        global_doc_id=h.doc_id,
                        text=index.passages[h.doc_id].text,
                        doc_insert_time=index.passages[h.doc_id].inserted,
                    )
                    for h in hybrid
                }
                features = feature_row(
                    extract_features(query, None, lexical, dense, hybrid, documents),
                    version_features(query, [index.passages[d].text for d in fast[:10]]),
                )
            routing = {m: self.router.decide(m, query, features) for m in sorted(routed)}
            timed("routing", start)
        deep_routes = {m for m, decision in routing.items() if decision["deep"]}

        start = time.perf_counter()
        labels = version_families(head, index.trigrams, cfg.tau)
        timed("version_families", start)
        selected = families_to_score(labels, cfg.touch_top, cfg.min_family_size)
        ce: dict[int, float] = {}
        wanted = CE_METHODS & set(methods)
        if deep_routes:
            wanted = wanted | {"global_fused"}
        if wanted:
            to_score = (
                list(head)
                if HEAD_CE_METHODS & wanted
                else [d for d, lab in zip(head, labels, strict=True) if lab in selected]
            )
            start = time.perf_counter()
            if to_score:
                values = self.reranker.score(query, [index.passages[d].text for d in to_score])
                ce = dict(zip(to_score, map(float, values), strict=True))
            timed("cross_encoder", start)
            for name, order in rerank_head(head, labels, ce, wanted, cfg).items():
                rankings[name] = order + tail
        for method, decision in routing.items():
            rankings[method] = rankings["global_fused"] if decision["deep"] else list(fast)
            decision["required_ce_pairs"] = len(head) if decision["deep"] else 0

        sizes: dict[int, list[int]] = {}
        for d, lab in zip(head, labels, strict=True):
            sizes.setdefault(lab, []).append(d)
        families, family_of = [], {}
        for lab, members in sizes.items():
            if len(members) < cfg.min_family_size:
                continue
            family = Family(len(families) + 1, tuple(members), lab in selected)
            families.append(family)
            family_of |= {d: family.family_id for d in members}

        metrics = {}
        if gold is not None:
            metrics = {
                m: {"ndcg_at_10": ndcg_at_k(r, gold, 10), "recall_at_10": recall_at_k(r, gold, 10)}
                for m, r in rankings.items()
                if m in methods
            }
        return SearchOutcome(
            rankings={m: r for m, r in rankings.items() if m in methods},
            fast_rank={d: i + 1 for i, d in enumerate(fast)},
            families=families,
            family_of=family_of,
            ce_scores=ce,
            timings_ms=timings,
            gold=gold,
            metrics=metrics,
            routing=routing,
        )
