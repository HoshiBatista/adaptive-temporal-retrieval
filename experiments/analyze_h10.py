"""Fixed cyclic-seed comparisons for H10, with replay of the two new models."""

import argparse
from pathlib import Path

import analyze_nc27_training as replay
import nc27b_fusion as fusion
import numpy as np
import run_h10 as study

from temporalproof.data.source import sha256_file
from temporalproof.evaluation.budget_policy import write_new
from temporalproof.evaluation.metrics import ndcg_at_k
from temporalproof.evaluation.transfer_t1 import grouped_interval_at

EXPORT = Path("experiments/results/h10_v1.json")


def evaluate():
    model = study.configure()
    plan = model.pilot.read(study.PLAN)
    base = model.check_base(plan)
    for name in plan["jobs"]:
        terminal = model.pilot.read(study.ROOT / name / "terminal.json")
        if terminal["state"] != "finished":
            raise ValueError("both random seeds required")
    for name in plan["jobs"]:
        replay.checked(name, plan, base)
    groups = fusion.canonical_groups(
        plan, fusion.SplitManifest.model_validate_json(fusion.DEFAULT_SPLIT.read_text())
    )
    oldplan = fusion.read(fusion.PLAN)
    ranks, _ = fusion.rankings(oldplan, plan["score_ids"])
    ranks["R1729"] = ranks["R"]
    for seed in (1730, 1731):
        rows = model.pilot.read(study.ROOT / f"random{seed}" / "rankings.json")
        ranks[f"R{seed}"] = [r["dense"] for r in rows]
    output = {}
    for s, nxt in ((1729, 1730), (1730, 1731), (1731, 1729)):
        for variant, code in [("source", f"S{s}"), ("other", f"O{s}"), ("replica", f"R{nxt}")]:
            output[f"{variant}{s}"] = [
                fusion.fuse(b, r, r, second)
                for b, r, second in zip(ranks["B"], ranks[f"R{s}"], ranks[code], strict=True)
            ]
        output[f"single{s}"] = [
            fusion.fuse(b, r, r) for b, r in zip(ranks["B"], ranks[f"R{s}"], strict=True)
        ]
    gold = fusion.projected_inputs(set(plan["score_ids"]), labels=True)
    values = {
        name: np.array(
            [ndcg_at_k(r, gold[q], 10) for r, q in zip(rows, plan["score_ids"], strict=True)]
        )
        for name, rows in output.items()
    }
    primary = {}
    for control in ("replica", "other"):
        diffs = np.array(
            [values[f"source{s}"] - values[f"{control}{s}"] for s in (1729, 1730, 1731)]
        )
        delta = diffs.mean(axis=0)
        primary[f"source_minus_{control}"] = {
            "delta": float(delta.mean()),
            "ci975": grouped_interval_at(delta, groups, 1729, 4000, 0.975),
            "per_seed": [float(v.mean()) for v in diffs],
        }
    return {
        "scope": "H10 first-stage fixed-fusion Company development",
        "queries": len(groups),
        "groups": len(set(groups)),
        "primary_family": primary,
        "means": {k: float(v.mean()) for k, v in values.items()},
        "plan_sha256": sha256_file(study.PLAN),
        "script_sha256": sha256_file(Path(__file__)),
        "runtime_measured": False,
        "single_encoder_weight_tuned": False,
        "reserve_opened": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = evaluate()
    if args.verify:
        if result != fusion.read(EXPORT):
            raise ValueError("H10 replay differs")
        print("H10 new-model and fusion replay passed")
    else:
        write_new(EXPORT, result)
        print(result["primary_family"])
