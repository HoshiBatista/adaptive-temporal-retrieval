"""Post-hoc input-contract audit; no labels, model fitting or neural inference."""

import argparse
import json
from pathlib import Path

import numpy as np
import run_nc17_precision as pilot
from run_nc18_router import PLAN, TRAIN

from temporalproof.data.source import sha256_file
from temporalproof.routing.adaptive import FEATURE_NAMES
from temporalproof.routing.utility import _predict, feature_values

EXPORT = Path("experiments/results/nc18_router_contract_v1.json")


def audit():
    plan = pilot.read(PLAN)
    pilot.check(plan)
    previous = Path("artifacts/router_nested_cuda_v1/inner0")
    summary = pilot.read(previous / "summary.json")
    predictions = previous / "predictions.jsonl"
    if sha256_file(predictions) != summary["predictions_sha256"]:
        raise ValueError("original feature trace drift")
    pipeline_path = Path("configs/experiments/nc12_service_pipeline.json")
    pipeline = pilot.read(pipeline_path)
    lineage = Path("artifacts/nc10_external_v1/final_model_manifest.json")
    if sha256_file(lineage) != pipeline["training_manifest_sha256"]:
        raise ValueError("policy training lineage drift")
    router_path = lineage.parent / "router.json"
    if (
        sha256_file(router_path) != pilot.read(lineage)["router_sha256"]
        or pilot.read(router_path) != pipeline["policy"]
    ):
        raise ValueError("service policy differs from training export")
    terminal = pilot.read(TRAIN / "terminal.json")
    if terminal["plan_sha256"] != sha256_file(PLAN):
        raise ValueError("collection belongs to another plan")
    for name, digest in terminal["hashes"].items():
        if sha256_file(TRAIN / name) != digest:
            raise ValueError("new training trace drift")
    old = {r["query_id"]: r["features"] for r in pilot.rows(predictions)}
    new = {r["query_id"]: r["features"] for r in pilot.rows(TRAIN / "traces.jsonl")}
    ids, params = plan["ids"], pipeline["policy"]
    if set(new) != set(ids) or set(old) != set(ids):
        raise ValueError("same409training queries required")
    old_rows, new_rows = [old[q] for q in ids], [new[q] for q in ids]

    def score(rows):
        return _predict(params, feature_values(rows, FEATURE_NAMES))

    before, after = score(old_rows), score(new_rows)
    changed = {}
    contributions = []
    for name in FEATURE_NAMES:
        swapped = [row | {name: new[q][name]} for row, q in zip(old_rows, ids, strict=True)]
        delta = score(swapped) - before
        contributions.append(delta)
        changed[name] = {
            "changed_queries": sum(old[q][name] != new[q][name] for q in ids),
            "original_missing": sum(old[q][name] is None for q in ids),
            "service_missing": sum(new[q][name] is None for q in ids),
            "mean_old": float(np.mean([old[q][name] for q in ids if old[q][name] is not None]))
            if any(old[q][name] is not None for q in ids)
            else None,
            "mean_service": float(np.mean([new[q][name] for q in ids if new[q][name] is not None]))
            if any(new[q][name] is not None for q in ids)
            else None,
            "mean_linear_score_change_if_only_this_feature_replaced": float(delta.mean()),
        }
    if not np.allclose(np.sum(contributions, axis=0), after - before, atol=1e-12, rtol=0):
        raise ValueError("linear score decomposition mismatch")
    threshold = params["threshold"]
    return {
        "scope": "post-hoc label-free contract audit, not causal quality attribution",
        "queries": len(ids),
        "original_feature_deep_queries": int((before > threshold).sum()),
        "service_feature_deep_queries": int((after > threshold).sum()),
        "route_flips": int(((before > threshold) != (after > threshold)).sum()),
        "mean_predicted_gain_score_change": float((after - before).mean()),
        "feature_changes": changed,
        "known_source_contracts": {
            "original": "query_insert_time known, sparse/dense/hybrid features from top100",
            "service": "query insertion unknown, sparse/dense/hybrid features from top300",
        },
        "gold_read": False,
        "counterfactual_changes_service": False,
        "latency_or_quality_effect_proved": False,
        "input_sha256": {
            str(p): sha256_file(p)
            for p in (
                PLAN,
                pipeline_path,
                lineage,
                router_path,
                previous / "summary.json",
                predictions,
                TRAIN / "terminal.json",
                TRAIN / "traces.jsonl",
            )
        },
        "script_sha256": sha256_file(Path(__file__)),
        "warning": (
            "Mechanical score/route differences on the same IDs; "
            "cannot assign quality failure to one feature change."
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = audit()
    if args.verify:
        if result != pilot.read(EXPORT):
            raise ValueError("contract replay differs")
        print("NC18 contract/source/route replay passed")
    else:
        pilot.write_new(EXPORT, result)
        print(
            json.dumps(
                {
                    k: result[k]
                    for k in (
                        "queries",
                        "original_feature_deep_queries",
                        "service_feature_deep_queries",
                        "route_flips",
                    )
                }
            )
        )
