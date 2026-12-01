"""Fit router on cross-fitted inner targets; evaluate once on the procedural outer holdout."""

import argparse
import json
from pathlib import Path

import numpy as np

from temporalproof.data.source import sha256_file
from temporalproof.evaluation.baseline import _write_json, source_snapshot
from temporalproof.evaluation.pilot import read_rows
from temporalproof.evaluation.transfer_t1 import grouped_interval_at
from temporalproof.routing.adaptive import budget_threshold, mixed_quality, random_expectation
from temporalproof.routing.utility import fit_policy, predeep_decisions, serial_decisions
from temporalproof.training.nested_plan import NestedConfig, ids_digest, load_plan

ARMS = ("global_fused", "family_fused")


def load_fold(config, plan, name):
    root = Path(config.root) / name
    summary = json.loads((root / "summary.json").read_text())
    expected = next(f for f in plan["folds"] if f["name"] == name)
    if (
        summary["fold"] != expected
        or summary["new_validation_transfer_test_inference"]
        or summary["plan_sha256"] != config.plan_sha256
        or summary["fit_ids_sha256"] != ids_digest(expected["fit_ids"])
        or summary["score_ids_sha256"] != ids_digest(expected["score_ids"])
    ):
        raise ValueError("fold provenance/partition mismatch")
    for checkpoint, key in [
        ("r2b_checkpoint", "r2b_checkpoint_sha256"),
        ("r3_checkpoint", "r3_checkpoint_sha256"),
    ]:
        if sha256_file(root / checkpoint / "model.safetensors") != summary[key]:
            raise ValueError("fold weights changed")
    if sha256_file(root / "outcomes.jsonl") != summary["outcomes_sha256"]:
        raise ValueError("fold outcomes changed")
    rows = read_rows(root / "outcomes.jsonl")
    if [r["query_id"] for r in rows] != expected["score_ids"]:
        raise ValueError("outcomes are not this fold score partition")
    return rows, summary


def fit_from_inner(config, plan):
    rows = []
    hashes = {}
    for number in range(config.inner_splits):
        name = f"inner{number}"
        fold, _ = load_fold(config, plan, name)
        rows.extend(fold)
        hashes[name] = sha256_file(Path(config.root) / name / "summary.json")
    rows = sorted(rows, key=lambda r: r["query_id"])
    if [r["query_id"] for r in rows] != plan["router_fit_ids"]:
        raise ValueError("router targets not covered exactly once")
    features = [r["features"] for r in rows]
    models = {
        "arms": {},
        "density_thresholds": {
            str(b): budget_threshold([f["top10_mean_pairwise_jaccard"] for f in features], b)
            for b in config.budgets
        },
        "fit_ids_sha256": ids_digest(plan["router_fit_ids"]),
        "plan_sha256": config.plan_sha256,
        "fit_scope": "inner held-fold outcomes only; outer queries excluded from all fits",
    }
    targets = {}
    for arm in ARMS:
        gains = np.array(
            [r["quality"][arm]["ndcg_at_10"] - r["quality"]["fast"]["ndcg_at_10"] for r in rows]
        )
        costs = np.array([r["cost_seconds"][arm] for r in rows])
        models["arms"][arm] = {
            kind: fit_policy(features, gains, costs, kind=kind, config=config)
            for kind in ("full", "no_temporal")
        }
        targets[arm] = {
            "positive_gains": int((gains > 1e-12).sum()),
            "mean_gain": float(gains.mean()),
            "mean_cost_seconds": float(costs.mean()),
        }
    return models, {
        "stage": "NESTED_ROUTER_FIT",
        "queries": len(rows),
        "targets": targets,
        "inner_summary_sha256": hashes,
        "outer_outcomes_read": False,
        "hyperparameter_search": False,
    }


def paired(a, b, groups, config, level=0.95):
    delta = np.asarray(a) - np.asarray(b)
    return {
        "candidate": float(np.mean(a)),
        "control": float(np.mean(b)),
        "delta": float(delta.mean()),
        "interval_95": grouped_interval_at(
            delta, groups, config.seed, config.bootstrap_samples, 0.95
        ),
        "adjusted_level": level,
        "interval_adjusted": grouped_interval_at(
            delta, groups, config.seed, config.bootstrap_samples, level
        ),
        "gains_regressions_unchanged": [
            int((delta > 1e-12).sum()),
            int((delta < -1e-12).sum()),
            int((abs(delta) <= 1e-12).sum()),
        ],
    }


def evaluate_policies(rows, models, config, plan):
    ids = [r["query_id"] for r in rows]
    if ids != plan["outer_ids"]:
        raise ValueError("evaluation must be exact frozen outer partition")
    features = [r["features"] for r in rows]
    decisions = predeep_decisions(models, features, ids)
    for index, row in enumerate(rows):
        if row["decisions"] != serial_decisions(decisions, index):
            raise ValueError("saved pre-CE decisions do not reproduce")
    # The gold-derived qualities/costs enter after decision reconstruction/parity.
    groups = [str(plan["group_of"][str(q)]) for q in ids]
    fast = np.array([r["quality"]["fast"]["ndcg_at_10"] for r in rows])
    primary = {}
    curves = {}
    reference = {}
    for arm in ARMS:
        deep = np.array([r["quality"][arm]["ndcg_at_10"] for r in rows])
        costs = np.array([r["cost_seconds"][arm] for r in rows])
        reference[arm] = paired(deep, fast, groups, config)
        curves[arm] = {}
        for budget, policies in decisions[arm].items():
            qualities = {name: mixed_quality(fast, deep, mask) for name, mask in policies.items()}
            curve = {}
            for name, mask in policies.items():
                fraction = float(mask.mean())
                added = float(np.mean(costs * mask))
                cost_probability = float(np.clip(added / costs.mean(), 0, 1))
                recall = np.array(
                    [
                        r["quality"][arm if mask[i] else "fast"]["recall_at_10"]
                        for i, r in enumerate(rows)
                    ]
                )
                curve[name] = {
                    "ndcg_at_10": float(qualities[name].mean()),
                    "recall_at_10": float(recall.mean()),
                    "routed_fraction": fraction,
                    "modeled_added_ms_per_query": added * 1000,
                    "mean_scored_pairs_per_query": float(
                        np.mean([r["pairs"][arm] * mask[i] for i, r in enumerate(rows)])
                    ),
                    "vs_fast": paired(qualities[name], fast, groups, config),
                    "vs_random_same_calls": paired(
                        qualities[name], random_expectation(fast, deep, fraction), groups, config
                    ),
                    "vs_random_matched_expected_cost": paired(
                        qualities[name],
                        random_expectation(fast, deep, cost_probability),
                        groups,
                        config,
                    ),
                    "random_matched_cost_probability": cost_probability,
                }
            utility = qualities["utility"]
            curve["utility_vs_density_matched_calls"] = paired(
                utility, qualities["density_matched_calls"], groups, config
            )
            curve["utility_vs_logistic_matched_calls"] = paired(
                utility, qualities["logistic_matched_calls"], groups, config
            )
            curve["utility_vs_no_temporal_matched_calls"] = paired(
                utility, qualities["no_temporal_matched_calls"], groups, config
            )
            if budget == str(config.primary_budget):
                primary[arm] = {
                    "vs_random_same_calls": paired(
                        utility,
                        random_expectation(fast, deep, float(policies["utility"].mean())),
                        groups,
                        config,
                        1 - 0.05 / 4,
                    ),
                    "vs_density_matched_calls": paired(
                        utility, qualities["density_matched_calls"], groups, config, 1 - 0.05 / 4
                    ),
                }
            curves[arm][budget] = curve
    return {
        "stage": "NESTED_ROUTER_EVALUATION",
        "queries": len(rows),
        "groups": len(set(groups)),
        "fast_ndcg_at_10": float(fast.mean()),
        "candidate_recall_at_100": float(
            np.mean([r["quality"]["fast"]["recall_at_100"] for r in rows])
        ),
        "candidate_recall_at_300": float(
            np.mean([r["quality"]["fast"]["recall_at_300"] for r in rows])
        ),
        "primary": primary,
        "curves": curves,
        "always_deep_vs_fast": reference,
        "timing_scope": "modeled selective CE cost, not complete request latency",
        "history": "historically observed train; procedural holdout, not pristine test",
        "selection": "all deep arms/budgets retained; no post-hoc winner selection",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--phase", choices=("fit", "evaluate"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config = NestedConfig.model_validate_json(args.config.read_text())
    plan = load_plan(config)
    if args.output_dir.exists():
        parser.error("output exists")
    if args.phase == "fit":
        if (Path(config.root) / "outer/outcomes.jsonl").exists():
            raise ValueError("router freeze must precede outer inference")
        models, summary = fit_from_inner(config, plan)
        args.output_dir.mkdir(parents=True)
        _write_json(args.output_dir / "router_model.json", models)
        summary["router_sha256"] = sha256_file(args.output_dir / "router_model.json")
    else:
        path = Path(config.root) / "router_fit/router_model.json"
        models = json.loads(path.read_text())
        rows, outer = load_fold(config, plan, "outer")
        fit = json.loads((path.parent / "summary.json").read_text())
        if (
            sha256_file(path) != fit["router_sha256"]
            or outer["router_sha256"] != fit["router_sha256"]
        ):
            raise ValueError("outer did not use this frozen router")
        summary = evaluate_policies(rows, models, config, plan)
        args.output_dir.mkdir(parents=True)
        summary["router_sha256"] = fit["router_sha256"]
        summary["outer_summary_sha256"] = sha256_file(Path(config.root) / "outer/summary.json")
    summary.update(
        config=config.model_dump(),
        config_sha256=sha256_file(args.config),
        source_snapshot_sha256=source_snapshot(Path.cwd())["source_snapshot_sha256"],
        new_validation_transfer_test_inference=False,
    )
    _write_json(args.output_dir / "summary.json", summary)
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k in ("stage", "queries", "targets", "primary")}
        )
    )


if __name__ == "__main__":
    main()
