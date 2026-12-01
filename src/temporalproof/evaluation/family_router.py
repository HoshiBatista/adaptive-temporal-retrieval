"""Frozen-feature router for family-restricted CE; fitting uses Company train dev only."""

import argparse
import json
from pathlib import Path

import numpy as np

from temporalproof.data.source import sha256_file
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest
from temporalproof.evaluation.baseline import _write_json, source_snapshot
from temporalproof.evaluation.pilot import read_rows, write_rows
from temporalproof.evaluation.router_r4 import RouterR4Config, policy_outcome, rule_scores
from temporalproof.routing.adaptive import (
    budget_threshold,
    export_router,
    fit_logistic,
    matrix,
    route,
    score_router,
)


def matched_top(scores, ids, count):
    """Feature-only batch budget control; stable query-ID ties, no relevance/outcomes."""
    if (
        len(scores) != len(ids)
        or not 0 <= count <= len(ids)
        or len(set(ids)) != len(ids)
        or not np.isfinite(scores).all()
    ):
        raise ValueError("invalid matched-call inputs")
    selected = sorted(range(len(ids)), key=lambda i: (-scores[i], ids[i]))[:count]
    result = np.zeros(len(ids), dtype=bool)
    result[selected] = True
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("output exists")
    c = json.loads(args.config.read_text())
    r4root = Path(c["r4_run"])
    r4 = json.loads((r4root / "summary.json").read_text())
    if r4["fast_ranking_parity"]["mismatched"] != 0:
        raise ValueError("R4 fast parity failed")
    features = read_rows(r4root / "per_query.jsonl")
    f = {(r["partition"], r["query_id"]): r["features"] for r in features}
    devrows = read_rows(Path(c["dev_outcomes"]))
    valrows = read_rows(Path(c["validation_outcomes"]))
    dev = {r["query_id"]: r for r in devrows}
    val = {r["query_id"]: r for r in valrows}
    dids, vids = sorted(dev), sorted(val)
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    if not set(dids) <= set(split.query_ids("train")) or not set(vids) <= set(
        split.query_ids("validation")
    ):
        raise ValueError("invalid fitting/evaluation partitions")
    dx = matrix([f["internal_dev", q] for q in dids])
    vx = matrix([f["validation", q] for q in vids])
    df = np.array([dev[q]["fast_ndcg_at_10"] for q in dids])
    dd = np.array([dev[q]["r3"]["var_ce_a0.25_ndcg_at_10"] for q in dids])
    vf = np.array([val[q]["fast"]["ndcg_at_10"] for q in vids])
    vd = np.array([val[q]["var_ce_a0.25"]["ndcg_at_10"] for q in vids])
    vs = np.array([val[q]["seconds"] for q in vids])
    model = fit_logistic(dx, dd - df, c=c["logistic_c"], seed=c["seed"])
    dev_scores = model.predict_proba(dx)[:, 1]
    val_scores = model.predict_proba(vx)[:, 1]
    thresholds = {str(b): budget_threshold(dev_scores, b) for b in c["budgets"]}
    params = export_router(model, thresholds)
    if not np.allclose(score_router(params, vx), val_scores, atol=1e-12, rtol=0):
        raise ValueError("router export parity failed")
    dr = rule_scores([f["internal_dev", q] for q in dids])
    vr = rule_scores([f["validation", q] for q in vids])
    rule_thresholds = {
        name: {str(b): budget_threshold(score, b) for b in c["budgets"]}
        for name, score in dr.items()
    }
    params["rule_thresholds"] = rule_thresholds
    cfg = RouterR4Config(
        device="cuda", logistic_c=c["logistic_c"], budgets=tuple(c["budgets"]), seed=c["seed"]
    )
    group = {q: f"validation:{min(g)}" for g in split.groups["validation"] for q in g}
    labels = [group[q] for q in vids]
    policies = {}
    for b in c["budgets"]:
        learned = route(val_scores, thresholds[str(b)])
        matched = matched_top(vr["rule_near_duplicate_density"], vids, int(learned.sum()))
        policies[str(b)] = {
            "learned": policy_outcome(vf, vd, vs, learned, labels, cfg),
            "density_matched_calls": policy_outcome(vf, vd, vs, matched, labels, cfg),
            **{
                name: policy_outcome(
                    vf, vd, vs, route(score, rule_thresholds[name][str(b)]), labels, cfg
                )
                for name, score in vr.items()
            },
        }
    args.output_dir.mkdir(parents=True)
    _write_json(args.output_dir / "router_model.json", params)
    write_rows(
        args.output_dir / "validation_decisions.jsonl",
        [
            {"query_id": q, "router_score": float(val_scores[i]), "features": f["validation", q]}
            for i, q in enumerate(vids)
        ],
    )
    summary = {
        "stage": "FAMILY_ROUTER",
        "config": c,
        "config_sha256": sha256_file(args.config),
        "inputs": {
            "r2b_candidates_sha256": r4["inputs"]["r2b_candidates_sha256"],
            "r4_summary_sha256": sha256_file(r4root / "summary.json"),
            "dev_outcomes_sha256": sha256_file(Path(c["dev_outcomes"])),
            "validation_outcomes_sha256": sha256_file(Path(c["validation_outcomes"])),
        },
        "fit_queries": len(dids),
        "fit_positive_gains": int((dd > df + 1e-12).sum()),
        "validation_queries": len(vids),
        "validation_policies": policies,
        "thresholds": thresholds,
        "source_snapshot_sha256": source_snapshot(Path.cwd())["source_snapshot_sha256"],
        "provenance": (
            "Company training internal-dev gain targets; selection-biased/reused dev; "
            "no transfer fitting"
        ),
        "test_or_transfer_used": False,
    }
    _write_json(args.output_dir / "summary.json", summary)
    print(
        json.dumps(
            {"fit_positive_gains": summary["fit_positive_gains"], "validation": policies["0.25"]}
        )
    )


if __name__ == "__main__":
    main()
