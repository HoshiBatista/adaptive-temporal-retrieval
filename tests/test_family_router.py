import numpy as np
import pytest

from temporalproof.evaluation.family_router import matched_top


def test_matched_calls_stable_ties_and_budget_edges():
    assert matched_top([0.3, 0.3, 0.1], [20, 10, 30], 1).tolist() == [False, True, False]
    assert matched_top([1, 2], [1, 2], 0).sum() == 0
    assert matched_top([1, 2], [1, 2], 2).all()
    scores = [0.2, 0.9, 0.8]
    ids = [30, 20, 10]
    a = matched_top(scores, ids, 2)
    order = [2, 0, 1]
    b = matched_top([scores[i] for i in order], [ids[i] for i in order], 2)
    assert set(np.array(ids)[a]) == set(np.array(ids)[order][b])


@pytest.mark.parametrize(
    "scores,ids,count",
    [([1], [1, 2], 1), ([1, 2], [1, 1], 1), ([1], [1], 2), ([float("nan")], [1], 1)],
)
def test_matched_calls_reject_invalid_input(scores, ids, count):
    with pytest.raises(ValueError):
        matched_top(scores, ids, count)
