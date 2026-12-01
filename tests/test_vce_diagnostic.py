import pytest

from temporalproof.evaluation.vce_diagnostic import quadrant, source_mixture


def test_family_source_mixture_preserves_members_and_is_not_majority_label():
    assert source_mixture([1, 2, 3], {1: "a", 2: "a", 3: "b"}) == {
        "members": 3,
        "source_records": 2,
        "dominant_source_fraction": 2 / 3,
    }
    with pytest.raises(ValueError):
        source_mixture([1, 1], {1: "a"})


def test_pool_gains_do_not_imply_retrieval_gains():
    assert quadrant(0.1, -0.1) == "up_pool_down_retrieval"
    assert quadrant(0, 0.1) == "same_pool_up_retrieval"
    assert quadrant(1e-14, -1e-14) == "same_pool_same_retrieval"
