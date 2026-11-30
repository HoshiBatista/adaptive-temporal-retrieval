import pytest

from temporalproof.evaluation.candidate_union import union_ids


def test_union_protects_prefix_and_adds_novel_candidates_in_order():
    baseline = list(range(100))
    character = [*range(40, 90), *range(200, 250)]
    result = union_ids(baseline, character)
    assert result[:50] == baseline[:50]
    assert result[50:] == [*range(50, 90), *range(200, 210)]
    assert len(set(result)) == 100


def test_identical_candidates_are_preserved_and_invalid_inputs_rejected():
    baseline = list(range(100))
    assert union_ids(baseline, baseline) == baseline
    with pytest.raises(ValueError):
        union_ids(baseline, [1] * 100)
    with pytest.raises(ValueError):
        union_ids(baseline[:50], baseline)
