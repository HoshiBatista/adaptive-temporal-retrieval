import re
from datetime import date

from temporalproof.data.splits import normalize
from temporalproof.training.vce_ablation import isolated_variants, matched_groups

TEXT = "규정은 2024년 2월 29일부터 적용되고 기간은 6개월이며 지급률은 30%입니다"


def test_calendar_edits_keep_duration_percent_and_real_calendar_valid():
    variants = isolated_variants(TEXT, "date", 8, "fixed")
    assert 3 <= len(variants) <= 8
    for text in variants:
        assert "6개월" in text and "30%" in text
        y, m, d = map(int, re.findall(r"\d+", text)[:3])
        date(y, m, d)
        assert re.sub(r"\d+", "#", text) == re.sub(r"\d+", "#", TEXT)


def test_duration_edits_do_not_touch_calendar_or_percent():
    variants = isolated_variants(TEXT, "duration", 3, "fixed")
    assert len(variants) == 3
    assert all("2024년 2월 29일" in s and "30%" in s and "6개월" not in s for s in variants)
    assert isolated_variants(TEXT, "duration", 3, "fixed") == variants
    assert not isolated_variants("지급률 30%", "duration", 3, "fixed")


def test_unknown_year_and_invalid_dates_cannot_become_durations():
    assert not isolated_variants("6월 1일", "duration", 3, "fixed")
    assert not isolated_variants("2023년 2월 29일", "date", 3, "fixed")
    variants = isolated_variants("6월 1일 이후 2시간 동안", "duration", 3, "fixed")
    assert variants and all("6월 1일" in text for text in variants)


def test_forbidden_real_text_aliases_are_never_synthetic_negatives():
    original = isolated_variants(TEXT, "date", 3, "fixed")
    remaining = isolated_variants(TEXT, "date", 3, "fixed", {normalize(s) for s in original})
    assert not set(original) & set(remaining)


def test_all_arms_share_positive_support_width_and_distinct_siblings():
    texts = {
        1: TEXT,
        2: TEXT.replace("2024", "2020"),
        3: TEXT.replace("2024", "2016"),
        4: TEXT.replace("2024", "2012"),
        5: TEXT,
    }
    synthetic = {}
    arms = matched_groups(
        7,
        "query",
        list(texts),
        {1},
        texts,
        seed=1729,
        tau=0.5,
        forbidden_keys={normalize(t) for t in texts.values()},
        synthetic=synthetic,
    )
    assert all([(e.query_id, e.positive) for e in arm] == [(7, 1)] for arm in arms.values())
    assert all(len(e.negatives) == 3 for arm in arms.values() for e in arm)
    assert arms["real_only"][0].negatives == (2, 3, 4)
    assert len(synthetic) == 6 and all(i < 0 for i in synthetic)
    assert all(5 not in e.negatives for arm in arms.values() for e in arm)


def test_insufficient_common_support_drops_positive_from_every_arm():
    arms = matched_groups(
        1,
        "query",
        [1, 2],
        {1},
        {1: TEXT, 2: "other"},
        seed=1,
        tau=0.5,
        forbidden_keys=set(),
        synthetic={},
    )
    assert all(not arm for arm in arms.values())
