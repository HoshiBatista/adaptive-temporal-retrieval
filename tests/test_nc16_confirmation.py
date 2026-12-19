import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path("experiments").resolve()))
from check_nc16_confirmation import readiness  # noqa: E402


def valid_spec():
    return {
        "ni_margin": 0.01,
        "margin_justification_before_confirmation": "independent requirement",
        "fresh_cohort": {
            "outcomes_previously_exposed": False,
            "group_overlap_audit_passed": True,
            "fixed_before_outcomes": True,
            "id_manifest_sha256": "a" * 64,
        },
        "precision_pilot_matches_frozen_deployment": True,
        "required_groups": 500,
    }


def test_observed_cohort_and_mismatched_policy_block_confirmation():
    spec = valid_spec()
    assert readiness(spec)["ready_for_confirmatory_inference"]
    spec["fresh_cohort"]["outcomes_previously_exposed"] = True
    spec["precision_pilot_matches_frozen_deployment"] = False
    result = readiness(spec)
    assert not result["ready_for_confirmatory_inference"]
    assert len(result["blocked_reasons"]) == 2
    assert not result["confirmatory_inference_executed"]


def test_margin_cannot_be_chosen_by_boolean_or_missing_requirement():
    spec = valid_spec()
    spec["ni_margin"] = True
    with pytest.raises(ValueError, match="margin"):
        readiness(spec)
    spec["ni_margin"] = 0.01
    spec["margin_justification_before_confirmation"] = None
    assert not readiness(spec)["ready_for_confirmatory_inference"]
