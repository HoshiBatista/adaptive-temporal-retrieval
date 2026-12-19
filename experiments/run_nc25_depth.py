"""Frozen cached adaptive-depth study, with new latency collection kept separate."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import run_nc24_predictability as prior
from nc18_router_analysis import matched_top
from nc25_allocation import DEPTHS, allocate

from temporalproof.data.source import sha256_file
from temporalproof.evaluation.metrics import ndcg_at_k
from temporalproof.evaluation.selective_latency import selective_fusion
from temporalproof.evaluation.transfer_t1 import grouped_interval_at
from temporalproof.routing.utility import feature_values

ROOT = Path("artifacts/nc25_depth_v1")
EXPORT = Path("experiments/results/nc25_depth_v1.json")
PROTOCOL = Path("docs/nc25_depth_protocol_ru.md")


def quality(rows, ids):
    gold = prior.old.pilot.projected_inputs(set(ids), labels=True)
    values = []
    for r in rows:
        fast = r["rankings"]["fast"]
        ranks = [fast] + [
            selective_fusion(fast, {d: r["ce_logits"][str(d)] for d in fast[:k]}, k)
            for k in DEPTHS[1:]
        ]
        if ranks[-1] != r["rankings"]["global_fused"]:
            raise ValueError("full path parity failed")
        values.append([ndcg_at_k(rank, gold[r["query_id"]], 10) for rank in ranks])
    return np.array(values)


def freeze_decisions():
    plan, train, score = prior.inputs()
    target = quality(train, plan["ids"])
    x = feature_values([r["features"] for r in train], prior.FEATURE_NAMES)
    z = feature_values([r["features"] for r in score], prior.FEATURE_NAMES)
    predicted = np.column_stack(
        [np.zeros(len(score))]
        + [
            prior.fit_scores(x, target[:, j] - target[:, 0], np.arange(len(train)), z)
            for j in range(1, 5)
        ]
    )
    if len(score) % 4:
        raise ValueError("binary exact budget requires query count divisible by four")
    adaptive = allocate(predicted, 25 * len(score))
    binary = matched_top(predicted[:, 4], plan["score_ids"], len(score) // 4).astype(int) * 4
    return {
        "predictions": predicted.tolist(),
        "adaptive": adaptive.tolist(),
        "binary": binary.tolist(),
    }


def evaluate(frozen):
    plan, _, score = prior.inputs()
    values = quality(score, plan["score_ids"])
    decisions = frozen["decisions"]
    n = len(score)
    outcomes = {name: values[np.arange(n), decisions[name]] for name in ("adaptive", "binary")}
    outcomes["fixed25"] = values[:, 2]
    outcomes["random_binary_expectation"] = values[:, 0] + 0.25 * (values[:, 4] - values[:, 0])
    groups = [plan["score_group_of"][str(q)] for q in plan["score_ids"]]
    primary = {}
    for name in ("binary", "fixed25"):
        delta = outcomes["adaptive"] - outcomes[name]
        primary[f"adaptive_minus_{name}"] = {
            "delta": float(delta.mean()),
            "ci975": grouped_interval_at(delta, groups, 1729, 4000, 0.975),
        }
    for name in ("adaptive", "binary"):
        if int(DEPTHS[decisions[name]].sum()) != 25 * n:
            raise ValueError("budget drift")
    return {
        "scope": "Previously observed Company official-train batch development",
        "queries": n,
        "groups": len(set(groups)),
        "train_queries": len(plan["ids"]),
        "total_ce_pairs_proxy": 25 * n,
        "primary_family": primary,
        "means_ndcg10": {name: float(v.mean()) for name, v in outcomes.items()},
        "adaptive_depth_counts": {
            str(k): decisions["adaptive"].count(j) for j, k in enumerate(DEPTHS)
        },
        "frozen_sha256": sha256_file(ROOT / "frozen.json"),
        "new_policy_latency_measured": False,
        "reserve_outcomes_opened": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "evaluate", "verify"])
    action = parser.parse_args().action
    if action == "freeze":
        if (
            ROOT.exists()
            or subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        ):
            raise ValueError("new root and clean committed source required")
        decisions = freeze_decisions()
        ROOT.mkdir()
        prior.old.pilot.write_new(
            ROOT / "frozen.json",
            {
                "decisions": decisions,
                "source_commit": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True
                ).strip(),
                "hashes": {
                    str(p): sha256_file(p)
                    for p in (
                        Path(__file__),
                        Path("experiments/nc25_allocation.py"),
                        Path(prior.__file__),
                        PROTOCOL,
                    )
                },
                "score_gold_loaded_for_fit": False,
            },
        )
        print(sha256_file(ROOT / "frozen.json"))
        return
    frozen = prior.old.pilot.read(ROOT / "frozen.json")
    for name, digest in frozen["hashes"].items():
        if sha256_file(Path(name)) != digest:
            raise ValueError("source drift")
    if action == "verify" and freeze_decisions() != frozen["decisions"]:
        raise ValueError("training/allocation drift")
    result = evaluate(frozen)
    if action == "verify":
        if result != prior.old.pilot.read(EXPORT):
            raise ValueError("result replay drift")
        print("NC25 source/training/allocation/rank/gold/group-CI replay passed")
    else:
        prior.old.pilot.write_new(EXPORT, result)
        print(json.dumps(result["primary_family"]))


if __name__ == "__main__":
    main()
