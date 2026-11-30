from datetime import datetime

import pytest

from temporalproof.evaluation.error_decomposition import char_trigrams
from temporalproof.retrieval.version_families import (
    as_of_key,
    families,
    oracle_key,
    reorder_within_families,
)


def test_families_link_near_duplicates_transitively_and_keep_others_apart():
    texts = [
        "휴직 규정은 2022년 6월 1일부터 적용",
        "휴직 규정은 2021년 6월 1일부터 적용",
        "휴직 규정은 2020년 6월 1일부터 적용",
        "연차 사용 일수는 15일입니다",
    ]
    labels = families([char_trigrams(t) for t in texts], 0.5)
    assert labels[0] == labels[1] == labels[2] != labels[3]


@pytest.mark.parametrize("tau", [0, 1.5])
def test_tau_is_validated(tau):
    with pytest.raises(ValueError):
        families([frozenset({"abc"})], tau)


def test_reordering_stays_inside_family_slots():
    ranking = [10, 20, 11, 30, 12]
    labels = [1, 2, 1, 3, 1]
    rank = {d: i for i, d in enumerate(ranking)}
    reordered = reorder_within_families(ranking, labels, oracle_key({12}, rank))
    assert reordered == [12, 20, 10, 30, 11]
    assert [reordered[i] for i in (1, 3)] == [20, 30]


def test_as_of_prefers_latest_effective_before_anchor_then_unknown_then_future():
    rank = {1: 0, 2: 1, 3: 2, 4: 3}
    starts = {
        1: datetime(2023, 1, 1),
        2: datetime(2021, 1, 1),
        3: datetime(2022, 6, 1),
        4: None,
    }
    key = as_of_key(datetime(2022, 7, 1), starts, rank)
    assert sorted(rank, key=key) == [3, 2, 4, 1]


def test_as_of_without_anchor_keeps_fast_order():
    rank = {1: 0, 2: 1}
    key = as_of_key(None, {1: datetime(2020, 1, 1), 2: datetime(2021, 1, 1)}, rank)
    assert sorted(rank, key=key) == [1, 2]
