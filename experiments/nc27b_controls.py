"""Post-hoc sensitivity checks after seeing NC27b, with no model selection."""

import argparse
from pathlib import Path

import nc27b_fusion as pilot
import numpy as np

from temporalproof.data.source import sha256_file
from temporalproof.evaluation.budget_policy import write_new
from temporalproof.evaluation.metrics import ndcg_at_k, recall_at_k
from temporalproof.evaluation.transfer_t1 import grouped_interval_at

EXPORT = pilot.RESULTS / "nc27b_controls_v1.json"


def evaluate():
    plan = pilot.read(pilot.PLAN)
    pilot.check(pilot.DEFAULT_SPLIT, plan["hashes"][str(pilot.DEFAULT_SPLIT)])
    groups = pilot.canonical_groups(
        plan, pilot.SplitManifest.model_validate_json(pilot.DEFAULT_SPLIT.read_text())
    )
    ids = plan["score_ids"]
    ranks, _ = pilot.rankings(plan, ids)
    variants = {
        "no_bm25": ("S1729", "R"),
        "double_random_weight": ("B", "S1729", "R", "R"),
        "other_record_instead": ("BO1729", "R"),
    }
    for key, inputs in variants.items():
        ranks[key] = [pilot.fuse(*row) for row in zip(*(ranks[k] for k in inputs), strict=True)]
    gold = pilot.projected_inputs(set(ids), labels=True)

    def metrics(name, metric, k):
        return np.array([metric(r, gold[q], k) for r, q in zip(ranks[name], ids, strict=True)])

    main = metrics("nested", ndcg_at_k, 10)
    if main.mean() != pilot.read(pilot.EXPORT)["means"]["nested"]["ndcg10"]:
        raise ValueError("primary method drift")
    controls = {}
    for key in variants:
        values = metrics(key, ndcg_at_k, 10)
        delta = main - values
        controls[key] = {
            "ndcg10": float(values.mean()),
            "recall100": float(metrics(key, recall_at_k, 100).mean()),
            "nested_minus_control": float(delta.mean()),
            "ci99_descriptive": grouped_interval_at(delta, groups, 1729, 4000, 0.99),
        }
    return {
        "scope": "post hoc controls added after NC27b, Company train, seed 1729",
        "pilot_sha256": sha256_file(pilot.EXPORT),
        "script_sha256": sha256_file(Path("experiments/nc27b_controls.py")),
        "controls": controls,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    output = evaluate()
    if args.verify:
        if output != pilot.read(EXPORT):
            raise ValueError("NC27b diagnostic drift")
        print("NC27b controls replay passed")
    else:
        write_new(EXPORT, output)
        print(output["controls"])
