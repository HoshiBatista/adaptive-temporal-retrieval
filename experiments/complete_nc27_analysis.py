"""Recover NC27 aggregation using its canonical group_of schema without changing fitted inputs."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import analyze_nc27_training as original
import numpy as np
import run_nc27_training as wrapper

from temporalproof.data.source import sha256_file
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest
from temporalproof.evaluation.transfer_t1 import grouped_interval_at

EXPORT = Path("experiments/results/nc27_training_v1.json")


def canonical_groups(plan, split):
    canonical = {q: str(min(g)) for g in split.groups["train"] for q in g}
    for q in plan["fit_ids"] + plan["score_ids"]:
        if plan["group_of"][str(q)] != canonical[q]:
            raise ValueError("noncanonical recorded group")
    if {canonical[q] for q in plan["fit_ids"]} & {canonical[q] for q in plan["score_ids"]}:
        raise ValueError("fit/score group overlap")
    return [canonical[q] for q in plan["score_ids"]]


def evaluate():
    wrapper.configure()
    plan = original.study.pilot.read(wrapper.PLAN)
    groups = canonical_groups(plan, SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text()))
    base = original.study.check_base(plan)
    for name in plan["jobs"]:
        terminal = original.study.pilot.read(wrapper.ROOT / name / "terminal.json")
        if terminal["state"] != "finished":
            raise ValueError("all ten jobs must finish before aggregation")
        published = Path(f"experiments/results/nc27_{name}_terminal_v1.json")
        if terminal != original.study.pilot.read(published):
            raise ValueError("published job differs")
    values = {name: original.checked(name, plan, base)[0] for name in plan["jobs"]}
    primary = {}
    for method in ("dense", "hybrid"):
        deltas = np.array(
            [
                values[f"matched_source{s}"][method]["ndcg10"]
                - values[f"matched_other{s}"][method]["ndcg10"]
                for s in (1729, 1730, 1731)
            ]
        )
        delta = deltas.mean(axis=0)
        primary[method] = {
            "delta": float(delta.mean()),
            "ci975": grouped_interval_at(delta, groups, 1729, 4000, 0.975),
            "per_seed_delta": [float(d.mean()) for d in deltas],
        }
    return {
        "scope": plan["scope"],
        "queries": len(groups),
        "groups": len(set(groups)),
        "steps": plan["steps"],
        "primary_family": primary,
        "means": {
            n: {m: {k: float(v.mean()) for k, v in ms.items()} for m, ms in methods.items()}
            for n, methods in values.items()
        },
        "reserve_outcomes_opened": False,
        "full_FC_replication": False,
        "analysis_recovery": {
            "reason": (
                "Original aggregator requested absent score_group_of; canonical group_of exists"
            ),
            "canonical_train_split_checked": True,
            "pinned_training_source_and_plan_unchanged": True,
            "script_sha256": sha256_file(Path(__file__)),
            "original_analyzer_sha256": sha256_file(Path(original.__file__)),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = evaluate()
    if args.verify:
        expected = original.study.pilot.read(EXPORT)
        # The completed analysis used the committed recovery snapshot. Verify that
        # provenance independently while comparing every scientific result exactly.
        snapshot = subprocess.check_output(
            ["git", "show", "3d5765a:experiments/complete_nc27_analysis.py"]
        )
        digest = hashlib.sha256(snapshot).hexdigest()
        if digest != expected["analysis_recovery"]["script_sha256"]:
            raise ValueError("recorded recovery source drift")
        result["analysis_recovery"]["script_sha256"] = digest
        if result != expected:
            raise ValueError("NC27 completed replay differs")
        print("NC27 canonical groups/source/checkpoint/support/embedding/gold/CI replay passed")
    else:
        original.study.pilot.write_new(EXPORT, result)
        print(json.dumps(result["primary_family"]))
