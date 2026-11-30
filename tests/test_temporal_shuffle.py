from collections import Counter

import numpy as np
import pytest

from temporalproof.evaluation.pair_logistic import permute_temporal_rows


def test_shuffle_preserves_joint_states_and_is_deterministic_without_mutation():
    dates = np.array([[0, 0]] * 60 + [[1, 0]] * 25 + [[1, 1]] * 15)
    original = dates.copy()
    shuffled = permute_temporal_rows(dates, 77)
    assert Counter(map(tuple, shuffled)) == Counter(map(tuple, dates))
    assert np.array_equal(dates, original)
    assert np.array_equal(shuffled, permute_temporal_rows(dates, 77))
    assert not np.array_equal(shuffled, dates)
    assert not np.array_equal(shuffled, permute_temporal_rows(dates, 78))


def test_missing_features_remain_unknown_and_invalid_shapes_are_rejected():
    assert np.array_equal(permute_temporal_rows(np.zeros((100, 2)), 12), np.zeros((100, 2)))
    with pytest.raises(ValueError):
        permute_temporal_rows(np.zeros((100, 3)), 12)


def test_match_only_shuffle_preserves_passage_availability_and_known_match_count():
    dates = np.array([[0, 0], [1, 1], [1, 0], [0, 0], [1, 1], [1, 0]] * 15)
    original = dates.copy()
    for seed in (1729, 1730, 1731):
        shuffled = permute_temporal_rows(dates, 77, match_only=True, seed=seed)
        assert np.array_equal(shuffled[:, 0], dates[:, 0])
        assert np.array_equal(shuffled[dates[:, 0] == 0], dates[dates[:, 0] == 0])
        assert shuffled[:, 1].sum() == dates[:, 1].sum()
        assert np.array_equal(
            shuffled, permute_temporal_rows(dates, 77, match_only=True, seed=seed)
        )
    assert np.array_equal(dates, original)


def test_match_only_shuffle_with_zero_or_one_known_pair_is_identity():
    for values in ([[0, 0]] * 5, [[0, 0], [1, 1], [0, 0]]):
        dates = np.array(values)
        assert np.array_equal(permute_temporal_rows(dates, 2, match_only=True), dates)
