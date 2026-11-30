from datetime import datetime

import pytest

from temporalproof.retrieval.version_selector import (
    FEATURE_NAMES,
    TextInfo,
    family_features,
    feature_matrix,
    query_anchor,
    text_info,
)


def info(tokens, dates=(), start=None):
    return TextInfo(frozenset(tokens), frozenset(dates), start)


def test_distinguishing_overlap_rewards_the_version_matching_query_specifics():
    query = info({"휴직", "6개월", "2022년"})
    members = [
        info({"휴직", "규정", "3개월", "2020년"}),
        info({"휴직", "규정", "6개월", "2022년"}),
    ]
    rows = family_features(query, members, [1.0, 1.0], [0, 1])
    assert rows[1]["distinct_overlap"] == 2 and rows[0]["distinct_overlap"] == 0
    assert rows[1]["numeric_distinct_overlap"] == 2
    assert rows[1]["query_distinct_coverage"] == 1.0
    assert rows[0]["first_stage_rank_in_family"] == 0.0


def test_date_relations_mark_the_latest_version_effective_by_the_anchor():
    anchor = datetime(2022, 7, 1)
    query = info(set(), {("day", anchor)})
    members = [
        info({"a"}, start=datetime(2021, 1, 1)),
        info({"b"}, start=datetime(2022, 6, 1)),
        info({"c"}, start=datetime(2023, 1, 1)),
        info({"d"}),
    ]
    rows = family_features(query, members, [0, 0, 0, 0], [0, 1, 2, 3])
    assert [r["latest_start_on_or_before_anchor"] for r in rows] == [0, 1, 0, 0]
    assert rows[2]["start_after_anchor"] == 1 and rows[3]["start_known"] == 0
    assert query_anchor(query) == anchor


def test_feature_rows_have_the_declared_columns_and_reject_misaligned_input():
    rows = family_features(info({"x"}), [info({"x"}), info({"y"})], [2.0, 0.0], [1, 0])
    assert feature_matrix(rows).shape == (2, len(FEATURE_NAMES))
    assert rows[0]["lexical_z_in_family"] > 0 > rows[1]["lexical_z_in_family"]
    with pytest.raises(ValueError):
        family_features(info(set()), [info(set())], [1.0, 2.0], [0])


def test_text_info_extracts_korean_dates_and_rule_start():
    passage = text_info("본 규정은 2022년 6월 1일부터 시행합니다.", str.split, passage=True)
    assert passage.start == datetime(2022, 6, 1)
    assert ("day", datetime(2022, 6, 1)) in passage.dates
