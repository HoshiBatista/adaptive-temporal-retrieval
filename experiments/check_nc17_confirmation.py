"""Updated readiness with audited cohort and matching policy, no confirmatory inference."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from check_nc16_confirmation import readiness
from nc17_transfer_data import groups_for, inputs

from temporalproof.data.source import sha256_file

SPEC = Path("configs/experiments/nc17_confirmation_gate_v2.json")
EXPORT = Path("experiments/results/nc17_confirmation_readiness_v2.json")


def inspect():
    spec = json.loads(SPEC.read_text())
    cohort = spec["fresh_cohort"]
    path = Path(cohort["manifest"])
    if sha256_file(path) != cohort["id_manifest_sha256"]:
        raise ValueError("reserved cohort drift")
    original = subprocess.check_output(["git", "show", "a4ad2ef:" + str(path)])
    if hashlib.sha256(original).hexdigest() != sha256_file(path):
        raise ValueError("reservation differs from pre-metric record")
    reserved = json.loads(path.read_text())
    dev = json.loads(Path("configs/experiments/nc17_transfer_v1.json").read_text())["queries"]
    _, queries = inputs()
    groups = groups_for(sorted(queries["ko"]), queries)
    if {groups[q] for q in reserved["ids"]} & {groups[q] for q in dev}:
        raise ValueError("dev/reserved overlap")
    pilot = json.loads(Path(spec["planning_pilot"]).read_text())
    if not pilot["matches_deployment_policy_weights"]:
        raise ValueError("pilot recipe mismatch")
    result = readiness(spec)
    if not spec["variance_population_transfer_established"]:
        result["blocked_reasons"].append("Company_variance_transfer_to_reserved_domain_unverified")
        result["ready_for_confirmatory_inference"] = False
    return {
        "readiness": result,
        "reserved_queries": len(reserved["ids"]),
        "reserved_groups": reserved["groups"],
        "matched_pilot_queries": pilot["planning"]["queries"],
        "input_sha256": {
            str(p): sha256_file(p)
            for p in (SPEC, path, Path(spec["planning_pilot"]), Path(__file__))
        },
        "new_quality_inference": False,
        "warning": "Margin and population assumptions remain open; no scientific certification.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    result = inspect()
    if a.verify:
        if result != json.loads(EXPORT.read_text()):
            raise ValueError("readiness replay mismatch")
    else:
        with EXPORT.open("x") as stream:
            stream.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["readiness"]))
