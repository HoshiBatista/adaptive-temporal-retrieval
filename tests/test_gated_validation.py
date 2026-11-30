from datetime import datetime

import numpy as np

from temporalproof.evaluation.gated_validation import gated_rank, rank_temporal
from temporalproof.retrieval.bm25 import Hit


def test_gate_bypasses_ranker_and_preserves_original_hits():
    hits = [Hit(2, 0.7), Hit(1, 0.6)]

    def forbidden(*args):
        raise AssertionError("closed gate invoked scorer")

    route, result = gated_rank("일반 규정은?", hits, {1: None, 2: None}, forbidden)
    assert not route
    assert result is hits


def test_gate_calls_ranker_only_for_fixed_rule():
    hits = [Hit(2, 0.7), Hit(1, 0.6)]
    calls = []

    def ranker(query, candidates):
        calls.append(query)
        return list(reversed(candidates))

    route, result = gated_rank(
        "2034년 5월 6일부터 시행된 정책은?",
        hits,
        {1: None, 2: datetime(1990, 1, 1)},
        ranker,
    )
    assert route and len(calls) == 1
    assert result == hits[::-1]


def test_frozen_temporal_ties_use_document_ids_and_keep_pool():
    hits = [Hit(2, 0.7), Hit(1, 0.6)]
    state = {
        "mean": np.zeros(6).tolist(),
        "scale": np.ones(6).tolist(),
        "coef": [np.zeros(6).tolist()],
        "intercept": [0.0],
    }
    ranked = rank_temporal(
        "query", hits, {1: set(), 2: set()}, {1: set(), 2: set()}, {1: None, 2: None}, state
    )
    assert [h.doc_id for h in ranked] == [1, 2]
    assert all(h.score == 0.0 for h in ranked)
