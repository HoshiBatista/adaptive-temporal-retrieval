import pytest

from temporalproof.evaluation.gate_robustness import (
    group_bucket,
    group_sensitivity,
    random_budget_control,
    validate_rows,
)
from temporalproof.evaluation.qet_ablation import ALL_METRICS


def test_influence_removes_whole_groups_and_uses_query_denominator():
    stats = group_sensitivity([0.5, 0.3, -0.1, 0.0], ["a", "a", "b", "c"])
    assert stats["query_weighted_delta"] == pytest.approx(0.175)
    assert stats["equal_group_weighted_delta"] == pytest.approx(0.1)
    assert stats["positive_negative_zero_groups"] == [1, 1, 1]
    removed = stats["remove_largest_positive_group_sums"]["1"]
    assert removed["remaining_queries"] == 2
    assert removed["delta"] == pytest.approx(-0.05)
    assert stats["leave_one_group_out_range"][0] == pytest.approx(-0.05)


def test_single_group_removal_is_undefined():
    stats = group_sensitivity([0.5, 0.3], ["a", "a"])
    assert stats["leave_one_group_out_range"] is None
    assert stats["remove_largest_positive_group_sums"]["1"]["delta"] is None


def test_random_budget_has_exact_zero_and_full_budget_limits():
    assert random_budget_control([0.3, -0.1], 0)["random_policy_95_percent_range"] == [0, 0]
    full = random_budget_control([0.3, -0.1], 2)
    assert full["expected_delta"] == pytest.approx(0.1)
    assert full["random_policy_95_percent_range"] == pytest.approx([0.1, 0.1])
    assert random_budget_control([0.3, -0.1], 1) == random_budget_control([0.3, -0.1], 1)


@pytest.mark.parametrize("values,groups", [([], []), ([float("nan")], ["a"]), ([1], [])])
def test_bad_grouped_values_rejected(values, groups):
    with pytest.raises(ValueError):
        group_sensitivity(values, groups)


def test_group_bucket_is_deterministic_and_in_range():
    assert group_bucket("family") == group_bucket("family")
    assert 0 <= group_bucket("family") < 5


def test_training_scope_and_fixed_bypass_are_enforced():
    baseline = {metric: 0.5 for metric in ALL_METRICS}
    always = {**baseline, "ndcg_at_10": 0.7}
    row = {"query_id": 1, "route": False, "baseline": baseline, "always": always, "gated": baseline}
    validate_rows([row], [1], {1: "train"})
    with pytest.raises(ValueError, match="train protocol"):
        validate_rows([row], [1], {2: "train"})
    with pytest.raises(ValueError, match="fixed decision"):
        validate_rows([{**row, "gated": always}], [1], {1: "train"})
