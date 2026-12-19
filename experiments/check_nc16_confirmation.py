"""Readiness audit only: never open fresh gold or convert reused queries into a test."""

import argparse
import json
from pathlib import Path

from temporalproof.data.source import sha256_file

SPEC = Path("configs/experiments/nc16_confirmation_gate_v1.json")
EXPORT = Path("experiments/results/nc16_confirmation_readiness_v1.json")


def readiness(spec):
    reasons = []
    margin = spec["ni_margin"]
    if margin is None:
        reasons.append("practical_quality_loss_margin_not_selected")
    elif isinstance(margin, bool) or not isinstance(margin, (int, float)) or not 0 < margin < 1:
        raise ValueError("NI margin must be a finite positive nDCG difference below1")
    if not spec["margin_justification_before_confirmation"]:
        reasons.append("independent_practical_margin_justification_missing")
    cohort = spec["fresh_cohort"]
    if cohort is None:
        reasons.append("fresh_query_group_audited_cohort_not_identified")
    elif (
        cohort.get("outcomes_previously_exposed") is not False
        or cohort.get("group_overlap_audit_passed") is not True
        or cohort.get("fixed_before_outcomes") is not True
        or not cohort.get("id_manifest_sha256")
    ):
        reasons.append("cohort_freshness_or_group_provenance_unverified")
    if spec["precision_pilot_matches_frozen_deployment"] is not True:
        reasons.append("precision_pilot_uses_different_policy_or_weights")
    if spec["required_groups"] is None:
        reasons.append("sample_size_for_this_deployment_not_justified")
    elif isinstance(spec["required_groups"], bool) or spec["required_groups"] < 2:
        raise ValueError("at least two independent groups required")
    return {
        "ready_for_confirmatory_inference": not reasons,
        "blocked_reasons": reasons,
        "confirmatory_inference_executed": False,
        "fresh_quality_claim": False,
        "selected_ni_margin": margin,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    spec = json.loads(SPEC.read_text())
    files = [SPEC, Path(__file__), Path(spec["deployment"]), Path(spec["planning_pilot"])]
    result = {
        "readiness": readiness(spec),
        "input_sha256": {str(p): sha256_file(p) for p in files},
        "scope": "readiness declarations are necessary; not independent scientific certification",
    }
    if args.verify:
        if result != json.loads(EXPORT.read_text()):
            raise ValueError("confirmation readiness replay mismatch")
        print("NC16 confirmatory readiness replay passed; no new inference")
    else:
        with EXPORT.open("x") as stream:
            stream.write(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result["readiness"]))


if __name__ == "__main__":
    main()
