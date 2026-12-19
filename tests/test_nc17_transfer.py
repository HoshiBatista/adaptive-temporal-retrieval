import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path("experiments").resolve()))
from nc17_transfer_data import groups_for  # noqa: E402


def test_annotation_variants_of_one_original_question_are_one_statistical_group():
    a, b, c = "a" * 20 + "_0", "a" * 20 + "_1", "b" * 20 + "_0"
    queries = {
        "ko": {a: "다른 질문 하나", b: "다른 질문 둘", c: "별개 내용"},
        "en": {a: "first text", b: "second text", c: "independent text"},
    }
    groups = groups_for([a, b, c], queries)
    assert groups[a] == groups[b] and groups[a] != groups[c]


def test_templates_join_across_roots_without_gold_and_unknown_identity_fails():
    a, b = "a" * 20 + "_0", "b" * 20 + "_0"
    q = {"ko": {a: "연도 2020 정책", b: "연도 2021 정책"}, "en": {a: "A policy", b: "Another"}}
    assert len(set(groups_for([a, b], q).values())) == 1
    with pytest.raises(ValueError, match="identity"):
        groups_for(["unknown"], {"ko": {"unknown": "text"}, "en": {"unknown": "text"}})
