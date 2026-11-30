import math
from itertools import permutations

import numpy as np
import pytest

from temporalproof.data.splits import SplitManifest
from temporalproof.data.timelyqa import Document, QueryRecord
from temporalproof.evaluation.error_decomposition import (
    char_trigrams,
    expected_gains,
    explicit_dates,
    gains_ndcg,
    identity_groups,
    jaccard,
    outcome_category,
    rank_pool,
    run,
)
from temporalproof.evaluation.metrics import ndcg_at_k


def doc(doc_id: int, text: str, inserted: str | None = "2022-01-01 00:00:00") -> Document:
    return Document(global_doc_id=doc_id, text=text, doc_insert_time=inserted)


def record(index: int, query: str, docs: list[Document], gold: list[int], asked: str):
    local = [i for i, d in enumerate(docs) if d.global_doc_id in gold]
    return QueryRecord(
        index=index,
        category="synthetic",
        query_ko=query,
        answer="synthetic",
        query_insert_time=asked,
        docs_ko=docs,
        gold_docs_final=local,
        gold_docs_final_global=gold,
    )


def test_expected_gains_order_groups_by_positive_density():
    assert expected_gains([(4, 1), (1, 1), (2, 0)], 4) == [1.0, 0.25, 0.25, 0.25]
    assert expected_gains([(1, 1)], 3) == [1.0, 0.0, 0.0]


def test_singleton_positive_groups_reach_perfect_ndcg():
    gains = expected_gains([(1, 1), (1, 1)], 10)
    assert gains_ndcg(gains, 2) == 1.0


def test_identical_gold_and_distractor_halve_expected_first_gain():
    members = {"same": [1, 2], "other": [3]}
    key_of = {1: "same", 2: "same", 3: "other"}
    groups = identity_groups({1}, members, key_of)
    assert groups == [(2, 1)]
    gains = expected_gains(groups, 10)
    assert gains[:2] == [0.5, 0.5]
    assert gains_ndcg(gains, 1) == pytest.approx(0.5 + 0.5 / math.log2(3))


def test_random_pool_expectation_equals_mean_over_all_permutations():
    exhaustive = np.mean([ndcg_at_k(list(p), {0, 1}, 4) for p in permutations(range(4))])
    assert gains_ndcg(expected_gains([(4, 2)], 4), 2) == pytest.approx(exhaustive)


@pytest.mark.parametrize("groups", [[(0, 0)], [(2, 3)], [(2, -1)]])
def test_invalid_groups_are_rejected(groups):
    with pytest.raises(ValueError):
        expected_gains(groups, 5)


def test_trigram_jaccard_ignores_whitespace_and_case():
    assert jaccard(char_trigrams("AB C D"), char_trigrams("abcd")) == 1.0
    assert jaccard(char_trigrams("abcd"), char_trigrams("wxyz")) == 0.0


def test_outcome_categories_follow_top10_and_pool_depth():
    ranking = list(range(200))
    assert outcome_category(ranking, {3}) == "positive_in_top10"
    assert outcome_category(ranking, {50}) == "positive_in_pool_below_top10"
    assert outcome_category(ranking, {150}) == "no_positive_in_pool"


def test_known_at_recency_prefers_latest_prior_then_future_then_unknown():
    docs = [
        doc(1, "a", "2021-01-01 00:00:00"),
        doc(2, "b", "2022-01-01 00:00:00"),
        doc(3, "c", "2024-01-01 00:00:00"),
        doc(4, "d", None),
    ]
    rec = record(0, "q", docs, [2], "2023-01-01 00:00:00")
    bm25 = {1: 0.0, 2: 0.0, 3: 9.0, 4: 9.0}
    assert rank_pool("known_at_recency", rec, bm25, {}) == [2, 1, 3, 4]


def test_date_overlap_counts_shared_explicit_dates_and_falls_back_to_bm25():
    docs = [doc(1, "2021년 1월 1일부터 적용"), doc(2, "2022년 6월 1일부터 적용"), doc(3, "x")]
    rec = record(0, "2022년 6월 1일 이후 규정은?", docs, [2], "2023-01-01 00:00:00")
    dates = {d.global_doc_id: explicit_dates(d.text) for d in docs}
    bm25 = {1: 5.0, 2: 0.0, 3: 1.0}
    assert rank_pool("date_overlap", rec, bm25, dates) == [2, 1, 3]
    assert rank_pool("bm25", rec, bm25, dates) == [1, 3, 2]


def test_unknown_pool_ranker_is_rejected():
    rec = record(0, "q", [doc(1, "a")], [1], "2023-01-01 00:00:00")
    with pytest.raises(ValueError, match="unknown"):
        rank_pool("oracle", rec, {1: 0.0}, {})


def _split(train: list[list[int]], validation: list[list[int]], test: list[list[int]]):
    return SplitManifest(
        dataset_sha256="0" * 64,
        seed=1,
        groups={"train": train, "validation": validation, "test": test},
        audit={},
    )


def test_run_refuses_test_partition():
    split = _split([[0]], [[1]], [[2]])
    with pytest.raises(ValueError, match="test is refused"):
        run([], split, ["test"])


def test_run_reports_identity_ceiling_on_duplicate_gold_text():
    shared = "휴직 규정 2022년 6월 1일부터 적용"
    records = [
        record(
            0,
            "휴직 규정 2022년 6월 1일",
            [doc(10, shared), doc(11, shared), doc(12, "휴직 규정 2021년 1월 1일부터 적용")],
            [10],
            "2023-01-01 00:00:00",
        ),
        record(
            1,
            "연차 규정",
            [doc(20, "연차 규정 본문"), doc(21, "무관한 문서")],
            [20],
            "2023-01-01 00:00:00",
        ),
        record(2, "held", [doc(30, "held text")], [30], "2023-01-01 00:00:00"),
    ]
    results, per_query = run(records, _split([[0]], [[1]], [[2]]), ["train", "validation"])
    row = per_query["train"][0]
    assert row["pool"]["text_identity_ceiling"]["success_at_1"] == 0.5
    assert row["corpus_text_identity_ceiling"]["ndcg_at_10"] < 1.0
    assert row["top10_nonrelevant_same_record"] >= 1
    assert per_query["validation"][0]["pool"]["text_identity_ceiling"]["ndcg_at_10"] == 1.0
    assert results["train"]["query_count"] == 1
    assert set(results) == {"train", "validation"}
