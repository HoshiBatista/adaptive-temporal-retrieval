import inspect
from datetime import datetime

from temporalproof.evaluation.date_gate import policy_date_gate


def test_gate_requires_explicit_policy_day_and_known_candidate_time():
    query = "2034년 5월 6일부터 시행된 정책은?"
    assert policy_date_gate(query, [None, datetime(2034, 5, 6)])
    assert not policy_date_gate(query, [None])
    assert not policy_date_gate("2034년 현재 규정은?", [datetime(2034, 5, 6)])
    assert not policy_date_gate("2034년 입사한 직원은?", [datetime(2034, 5, 6)])


def test_gate_needs_availability_without_current_query_outcomes_or_match_gold():
    assert set(inspect.signature(policy_date_gate).parameters) == {"query", "starts"}
    assert policy_date_gate("2034년 5월 6일부터 시행된 정책은?", [datetime(1990, 1, 1)])
