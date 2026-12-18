import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path("experiments").resolve()))
from nc15_support import decide, fit_guard, signature  # noqa: E402


def test_guard_keeps_related_queries_in_single_fit_or_calibration_group():
    queries = {i: "회사의 휴가 정책은 어떻게 되나요?" for i in range(100)}
    groups = {i: str(i // 2) for i in queries}
    model = fit_guard(queries, groups)
    assert {groups[q] for q in model["fit_ids"]}.isdisjoint(
        {groups[q] for q in model["calibration_ids"]}
    )
    assert decide(queries[0], model)["tuned"]
    assert not decide("How did historical events change?", model)["tuned"]
    assert not decide("", model)["tuned"]
    assert not decide("1", model)["script_tuned"]


def test_signature_normalizes_dates_and_rejects_mismatched_training_inputs():
    assert signature(" POLICY ２０２６ ") == signature("policy 2021")
    with pytest.raises(ValueError, match="must match"):
        fit_guard({1: "query"}, {2: "group"})


def test_decision_is_independent_of_outcomes_and_query_identifier():
    model = {"vocabulary": ["abc"], "threshold": 0.5, "dominant_script": "LATIN"}
    assert decide("abc", model) == {"support": 1.0, "tuned": True, "script_tuned": True}
    assert not decide("абв", model)["script_tuned"]
