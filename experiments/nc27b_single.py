"""Descriptive one-index cost control after observing the weighted NC27b comparison."""

import argparse
from pathlib import Path

import nc27b_fusion as pilot
import numpy as np

from temporalproof.data.source import sha256_file
from temporalproof.evaluation.budget_policy import write_new
from temporalproof.evaluation.metrics import ndcg_at_k, recall_at_k
from temporalproof.evaluation.transfer_t1 import grouped_interval_at

EXPORT = pilot.RESULTS / "nc27b_single_v1.json"


def evaluate():
    plan = pilot.read(pilot.PLAN)
    pilot.check(pilot.DEFAULT_SPLIT, plan["hashes"][str(pilot.DEFAULT_SPLIT)])
    groups = pilot.canonical_groups(
        plan, pilot.SplitManifest.model_validate_json(pilot.DEFAULT_SPLIT.read_text())
    )
    ids = plan["score_ids"]
    ranks, _ = pilot.rankings(plan, ids)
    pairs = list(zip(ranks["B"], ranks["R"], ranks["S1729"], strict=True))
    ranks["single"] = [pilot.fuse(b, r, r) for b, r, _ in pairs]
    ranks["weighted"] = [pilot.fuse(b, s, r, r) for b, r, s in pairs]
    gold = pilot.projected_inputs(set(ids), labels=True)
    scores = {
        key: np.array([ndcg_at_k(r, gold[q], 10) for r, q in zip(ranks[key], ids, strict=True)])
        for key in ("single", "weighted", "nested", "R")
    }
    delta = {key: scores[key] - scores["single"] for key in ("weighted", "nested", "R")}
    return {
        "scope": "additional post hoc cost control, Company train, seed 1729",
        "pilot_sha256": sha256_file(pilot.EXPORT),
        "script_sha256": sha256_file(Path("experiments/nc27b_single.py")),
        "bm25_plus_2R": {
            "ndcg10": float(scores["single"].mean()),
            "recall100": float(
                np.mean(
                    [
                        recall_at_k(r, gold[q], 100)
                        for r, q in zip(ranks["single"], ids, strict=True)
                    ]
                )
            ),
        },
        "minus_single": {
            k: {"delta": float(v.mean()), "ci99": grouped_interval_at(v, groups, 1729, 4000, 0.99)}
            for k, v in delta.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    output = evaluate()
    if args.verify:
        if output != pilot.read(EXPORT):
            raise ValueError("single control drift")
        print("Single encoder control replay passed")
    else:
        write_new(EXPORT, output)
        print(output)
