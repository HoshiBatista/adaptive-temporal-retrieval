import pytest

from temporalproof.evaluation.pair_audit import stratified_candidates


def test_each_band_supplies_one_unique_weak_text_and_positive_aliases_are_excluded():
    ranking = list(range(100))
    texts = {i: f"distinct {i}" for i in ranking}
    texts[0] = texts[26] = "positive"
    positive = {0}
    selected = stratified_candidates(ranking, positive, texts)
    assert len(selected) == 4
    assert [ranking.index(i) // 25 for i in selected] == list(range(4))
    assert 0 not in selected and 26 not in selected
    assert stratified_candidates(ranking, positive, texts) == selected


def test_empty_band_is_preserved_and_duplicate_input_rejected():
    ranking = list(range(100))
    texts = {i: "positive" if i < 25 else f"other {i}" for i in ranking}
    selected = stratified_candidates(ranking, {0}, texts)
    assert len(selected) == 3
    assert all(i >= 25 for i in selected)
    with pytest.raises(ValueError):
        stratified_candidates([0] * 100, {0}, texts)
