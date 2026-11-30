import pytest

from temporalproof.evaluation.pair_logistic import pair_features


def test_text_features_ignore_rank_and_score_even_when_rank_is_unavailable():
    args = ({"a"}, {"abc"}, {"a", "b"}, {"abc", "def"})
    assert pair_features(*args, 0, float("nan"), feature_set="text") == [0.5, 0.5]
    assert pair_features(*args, 99, 0.01, feature_set="text") == [0.5, 0.5]


def test_retrieval_features_ignore_text_and_partitions_reconstruct_full_vector():
    args = ({"a"}, {"abc"}, {"a", "b"}, {"abc", "def"})
    full = pair_features(*args, 2, 0.02)
    assert full == [
        *pair_features(*args, 2, 0.02, feature_set="text"),
        *pair_features(*args, 2, 0.02, feature_set="retrieval"),
    ]
    assert pair_features(set(), set(), set(), set(), 2, 0.02, feature_set="retrieval") == [
        0.5,
        0.02,
    ]
    with pytest.raises(ValueError):
        pair_features(*args, 2, 0.02, feature_set="unknown")
