"""Verify router training, frozen decisions, source/gold lineage and development conclusions."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import run_nc18_router as study
from audit_nc18_router_contract import audit
from nc18_router_analysis import fit_candidates, matched_top
from verify_cuda_followup import git_source_digest
from verify_nc18_router_cost import replay as cost_replay

from temporalproof.data.source import sha256_file
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest

EXPORT = Path("experiments/results/nc18_router_verification_v1.json")


def verify():
    plan = study.pilot.read(study.PLAN)
    study.pilot.check(plan)
    terminal = study.pilot.read(study.TRAIN / "terminal.json")
    published_collection = Path("experiments/results/nc18_collection_v1.json")
    if terminal != study.pilot.read(published_collection):
        raise ValueError("published collection differs")
    revision = terminal["source_commit"]
    if git_source_digest(revision) != plan["source_snapshot_sha256"]:
        raise ValueError("committed core differs")
    for path in (
        str(study.PLAN),
        "experiments/run_nc18_router.py",
        "experiments/nc18_router_analysis.py",
        str(study.PROTOCOL),
    ):
        if (
            subprocess.check_output(["git", "show", f"{revision}:{path}"])
            != Path(path).read_bytes()
        ):
            raise ValueError("executed study source/config differs")
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    canonical = {q: str(min(g)) for g in split.groups["train"] for q in g}
    inner = study.pilot.read(Path("artifacts/router_nested_cuda_v1/inner0/fold.json"))
    partitions = (inner["fit_ids"], plan["ids"], plan["score_ids"])
    groups = [{canonical[q] for q in ids} for ids in partitions]
    if any(groups[a] & groups[b] for a, b in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("group leakage")
    for name, ids in (("group_of", plan["ids"]), ("score_group_of", plan["score_ids"])):
        if plan[name] != {str(q): canonical[q] for q in ids}:
            raise ValueError("noncanonical groups")
    frozen = study.pilot.read(study.ROOT / "frozen.json")
    freeze_path = Path("experiments/results/nc18_router_freeze_v1.json")
    freeze = study.pilot.read(freeze_path)
    if (
        freeze["frozen_sha256"] != sha256_file(study.ROOT / "frozen.json")
        or frozen["score_gold_loaded_for_fit"]
    ):
        raise ValueError("pre-gold freeze differs")
    for name, digest in terminal["hashes"].items():
        if sha256_file(study.TRAIN / name) != digest:
            raise ValueError("training trace drift")
    traces = study.pilot.rows(study.TRAIN / "traces.jsonl")
    train_quality = study.quality(study.TRAIN, plan["ids"])
    refit = fit_candidates(
        [r["features"] for r in traces],
        train_quality["global_fused"] - train_quality["fast"],
        [canonical[q] for q in plan["ids"]],
    )
    if refit != frozen["models"]:
        raise ValueError("training-only model/OOF calibration replay differs")
    score = study.pilot.rows(study.SCORE / "traces.jsonl")
    count = sum(frozen["masks"]["gain_full@0.5"])
    density = matched_top(
        [r["features"]["top10_mean_pairwise_jaccard"] for r in score], plan["score_ids"], count
    )
    if not np.array_equal(density, frozen["masks"]["density_matched_primary"]):
        raise ValueError("batch density control differs")
    actual = study.evaluate()
    if actual != study.pilot.read(study.EXPORT):
        raise ValueError("published result differs")
    if audit() != study.pilot.read(Path("experiments/results/nc18_router_contract_v1.json")):
        raise ValueError("contract audit differs")
    if cost_replay() != study.pilot.read(
        Path("experiments/results/nc18_router_cost_replay_v1.json")
    ):
        raise ValueError("historical live cost replay differs")
    supported = all(
        actual["primary_family"][name]["interval_98_3333"][0] > 0
        for name in (
            "gain50_minus_same_count_random_expectation",
            "gain50_minus_density_same_count",
        )
    )
    return {
        "state": "passed",
        "collection_source_commit": revision,
        "model_fit_queries": len(partitions[0]),
        "router_fit_queries": len(partitions[1]),
        "router_score_queries": len(partitions[2]),
        "router_score_groups": len(groups[2]),
        "committed_source_and_original_gold_verified": True,
        "training_only_refit_and_oof_threshold_replay": True,
        "pre_gold_decisions_and_density_control_replayed": True,
        "primary_candidate_supported_in_development": supported,
        "equivalence_established": False,
        "confirmatory_ni_executed": False,
        "selected_ni_margin": None,
        "reserve_outcomes_opened": False,
        "service_policy_changed": False,
        "result_sha256": sha256_file(study.EXPORT),
        "freeze_sha256": sha256_file(freeze_path),
        "script_sha256": sha256_file(Path(__file__)),
        "warning": "Negative/inconclusive development evidence is not proof that all routers fail.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = verify()
    if args.verify:
        if result != study.pilot.read(EXPORT):
            raise ValueError("verification export differs")
        print("NC18 complete source/training/freeze/quality/cost replay passed")
    else:
        study.pilot.write_new(EXPORT, result)
        print(json.dumps(result))
