import numpy as np
import pytest
from service_fakes import TEXTS, make_engine

from temporalproof.evaluation.var_components import component_rankings
from temporalproof.service.engine import (
    DomainIndex,
    MethodUnavailable,
    Passage,
    Query,
    UnknownQuery,
    rerank_head,
    version_families,
)

ALL = ["lexical", "fast", "var_ce", "global_fused", "full_ce"]


def test_version_family_groups_near_duplicate_revisions():
    engine = make_engine()
    out = engine.search("company_policies", "2022년 6월 연차 일수", ALL)
    family = next(f for f in out.families if set(f.members) == {1, 2, 3})
    assert family.scored and all(out.family_of[d] == family.family_id for d in (1, 2, 3))
    assert all(d not in out.family_of for d in (4, 5, 6))


def test_var_ce_only_reorders_inside_families_and_scores_only_members():
    engine = make_engine()
    out = engine.search("company_policies", "2022년 6월 연차 일수", ["fast", "var_ce"])
    assert engine.reranker.pairs == 3  # family members only, not the whole head
    fast, var = out.rankings["fast"], out.rankings["var_ce"]
    family_slots = [i for i, d in enumerate(fast) if d in (1, 2, 3)]
    assert [var[i] for i in range(len(fast)) if i not in family_slots] == [
        fast[i] for i in range(len(fast)) if i not in family_slots
    ]
    assert sorted(var[i] for i in family_slots) == [1, 2, 3]


def test_served_arms_equal_the_research_component_rankings():
    engine = make_engine()
    query = "2022년 6월 연차 일수"
    out = engine.search("company_policies", query, ALL)
    head = out.rankings["fast"]
    index = engine.domain("company_policies")
    labels = version_families(head, index.trigrams, engine.config.tau)
    ce = dict(zip(head, engine.reranker.score(query, [TEXTS[d] for d in head]), strict=True))
    research = component_rankings(
        head, labels, ce, alpha=0.25, touch_top=engine.config.touch_top, min_size=2
    )
    assert out.rankings["var_ce"] == research["family_fused"]
    assert out.rankings["global_fused"] == research["global_fused"]
    assert out.rankings["full_ce"] == research["global_ce"]
    var_only = rerank_head(head, labels, {d: ce[d] for d in (1, 2, 3)}, ["var_ce"], engine.config)
    assert var_only["var_ce"] == research["family_fused"]


def test_metrics_only_for_known_unchanged_query():
    engine = make_engine()
    known = engine.search("company_policies", "2022년 6월 연차 일수", ["fast"], query_id=10)
    assert known.gold == {2} and 0 < known.metrics["fast"]["ndcg_at_10"] <= 1
    edited = engine.search("company_policies", "연차 일수", ["fast"], query_id=10)
    assert edited.gold is None and edited.metrics == {}
    with pytest.raises(UnknownQuery):
        engine.search("company_policies", "x", ["fast"], query_id=999)


def test_degrades_to_available_methods():
    lexical_only = make_engine(dense=False, rerank=False)
    assert lexical_only.available_methods("company_policies") == ["lexical"]
    with pytest.raises(MethodUnavailable):
        lexical_only.search("company_policies", "연차", ["fast"])
    no_ce = make_engine(rerank=False)
    assert no_ce.available_methods("company_policies") == ["lexical", "fast"]


def test_index_refuses_test_queries_and_misaligned_vectors():
    passages = {1: Passage(1, "a b c d")}
    with pytest.raises(ValueError, match="test-partition"):
        DomainIndex("d", passages, {5: Query(5, "q", "c", frozenset({1}), "test")}, None)
    with pytest.raises(ValueError, match="align"):
        DomainIndex("d", passages, {}, None, np.zeros((2, 4)))


def test_loader_builds_index_with_real_bm25_and_drops_test_queries():
    from temporalproof.data.timelyqa import QueryRecord
    from temporalproof.retrieval.korean_bm25 import TokenizedBM25
    from temporalproof.service.loader import build_index

    def record(index, text, gold):
        docs = [{"global_doc_id": d, "text": TEXTS[d]} for d in (1, 2, 3, 4)]
        local = [i for i, d in enumerate((1, 2, 3, 4)) if d == gold]
        return QueryRecord.model_validate(
            {
                "index": index,
                "category": "c",
                "query_ko": text,
                "answer": "",
                "docs_ko": docs,
                "gold_docs_final": local,
                "gold_docs_final_global": [gold],
            }
        )

    records = [record(1, "연차 일수", 2), record(2, "출장비", 4)]
    index = build_index(
        records,
        {1: "validation", 2: "test"},
        lambda docs: TokenizedBM25(docs, str.split),
        lambda name, ordered: None,
        "company_policies",
    )
    assert sorted(index.passages) == [1, 2, 3, 4] and list(index.queries) == [1]
    assert index.lexical.scores("연차 일수").shape == (4,)
