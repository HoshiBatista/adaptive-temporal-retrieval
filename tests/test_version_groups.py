import pytest

from temporalproof.training.version_groups import version_groups

TEXTS = {
    1: "휴직 규정은 2022년 6월 1일부터 적용되며 휴직 기간은 6개월입니다",
    2: "휴직 규정은 2021년 6월 1일부터 적용되며 휴직 기간은 3개월입니다",
    3: "휴직 규정은 2020년 6월 1일부터 적용되며 휴직 기간은 3개월입니다",
    4: "연차 휴가는 근무 연수에 따라 부여됩니다",
    5: "휴직 규정은 2022년 6월 1일부터 적용되며 휴직 기간은 6개월입니다",
}


def test_group_has_family_siblings_then_counterfactuals_at_fixed_width():
    synthetic = {}
    examples = version_groups(
        7,
        "q",
        [1, 2, 3, 4],
        {1},
        TEXTS,
        tau=0.5,
        width=6,
        max_siblings=4,
        seed=1,
        synthetic=synthetic,
    )
    assert len(examples) == 1
    negatives = examples[0].negatives
    assert len(negatives) == 5 and negatives[:2] == (2, 3)
    assert 4 not in negatives  # different family
    assert all(n < 0 for n in negatives[2:]) and set(negatives[2:]) <= set(synthetic)
    assert all(synthetic[n] not in TEXTS.values() for n in negatives[2:])


def test_text_aliases_of_positives_are_never_siblings():
    examples = version_groups(
        7, "q", [1, 5, 2], {1}, TEXTS, tau=0.5, width=4, max_siblings=4, seed=1, synthetic={}
    )
    assert 5 not in examples[0].negatives


def test_groups_without_enough_counterfactuals_are_dropped_and_args_validated():
    texts = {1: "숫자 없는 문장", 2: "다른 문장"}
    assert (
        version_groups(
            1, "q", [1, 2], {1}, texts, tau=0.5, width=3, max_siblings=0, seed=1, synthetic={}
        )
        == []
    )
    with pytest.raises(ValueError):
        version_groups(
            1, "q", [1], {1}, texts, tau=0.5, width=1, max_siblings=0, seed=1, synthetic={}
        )
