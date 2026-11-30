import numpy as np
import pytest

from temporalproof.data.timelyqa import Document
from temporalproof.evaluation.lexical_comparison import compare, query_metrics, rank
from temporalproof.retrieval.korean_bm25 import TokenizedBM25, content_tokens


def test_particles_and_endings_are_dropped():
    morphemes = [("규정", "NNG"), ("은", "JX"), ("적용", "NNG"), ("되", "XSV"), ("며", "EC")]
    assert content_tokens(morphemes) == ["규정", "적용"]


def test_number_and_unit_merge_into_one_token():
    morphemes = [("2022", "SN"), ("년", "NNB"), ("6", "SN"), ("월", "NNB"), ("1", "SN")]
    assert content_tokens(morphemes) == ["2022년", "6월", "1"]


def test_unit_without_number_stays_separate_and_latin_is_casefolded():
    assert content_tokens([("년", "NNB"), ("HR", "SL")]) == ["년", "hr"]


def _whitespace_tokens(text: str) -> list[str]:
    return text.split()


def test_tokenized_bm25_orders_by_score_then_id():
    docs = [
        Document(global_doc_id=3, text="휴직 규정"),
        Document(global_doc_id=1, text="휴직 규정"),
        Document(global_doc_id=2, text="연차 규정"),
        *[Document(global_doc_id=10 + i, text=f"기타 문서 {i}") for i in range(5)],
    ]
    index = TokenizedBM25(docs, _whitespace_tokens)
    assert [h.doc_id for h in index.search("휴직", 3)] == [1, 3, 2]
    assert not index.scores("").any()


def test_tokenized_bm25_rejects_duplicate_ids_and_bad_depth():
    doc = Document(global_doc_id=1, text="a")
    with pytest.raises(ValueError, match="unique"):
        TokenizedBM25([doc, doc], _whitespace_tokens)
    with pytest.raises(ValueError, match="top_k"):
        TokenizedBM25([doc], _whitespace_tokens).search("a", 0)


def test_rank_breaks_ties_by_id_and_truncates():
    assert rank(np.array([1.0, 2.0, 2.0]), np.array([30, 20, 10]), 2) == [10, 20]


def test_compare_reports_paired_delta_and_pool_misses():
    rows = [
        {"query_id": 0, "a": query_metrics([5, 6], {6}), "b": query_metrics([6, 5], {6})},
        {"query_id": 1, "a": query_metrics([7], {8}), "b": query_metrics([7], {8})},
    ]
    result = compare(rows, {0: "g0", 1: "g1"}, "a", "b")
    assert result["ndcg_at_10"]["delta"] > 0
    assert result["ndcg_gains_regressions_unchanged"] == [1, 0, 1]
    assert result["a_queries_without_positive_in_top100"] == 1
