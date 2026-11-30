import re

from temporalproof.training.counterfactual import PATTERN, counterfactuals

TEXT = "본 규정은 2022년 6월 1일부터 적용되며, 휴직 기간이 6개월 이상인 경우에 해당합니다."


def numbers(text: str) -> list[str]:
    return re.findall(r"\d+", text)


def test_variants_change_only_numbers_and_keep_the_wording():
    variants = counterfactuals(TEXT, 4, "seed")
    assert 1 <= len(variants) <= 4 and len(set(variants)) == len(variants)
    for variant in variants:
        assert variant != TEXT
        assert re.sub(r"\d+", "#", variant) == re.sub(r"\d+", "#", TEXT)
        assert numbers(variant) != numbers(TEXT)


def test_variants_are_deterministic_per_seed():
    assert counterfactuals(TEXT, 3, "a") == counterfactuals(TEXT, 3, "a")
    assert counterfactuals(TEXT, 3, "a") != counterfactuals(TEXT, 3, "b")


def test_month_duration_is_not_read_as_a_calendar_month():
    units = [m.group(3) for m in PATTERN.finditer("6개월 후 3월")]
    assert units == ["개월", "월"]


def test_calendar_values_stay_valid_and_forbidden_texts_are_excluded():
    for variant in counterfactuals("2021년 12월 31일", 10, "s"):
        year, month, day = map(int, numbers(variant))
        assert 1 <= month <= 12 and 1 <= day <= 31 and 2018 <= year <= 2024
    real_sibling = (
        "본 규정은 2021년 6월 1일부터 적용되며, 휴직 기간이 6개월 이상인 경우에 해당합니다."
    )
    assert real_sibling not in counterfactuals(TEXT, 20, "s", forbidden=[real_sibling])


def test_text_without_numbers_yields_nothing():
    assert counterfactuals("숫자가 없는 문장", 3, "s") == []
