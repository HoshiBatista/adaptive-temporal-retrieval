"""NC7: fit frozen linear/nonlinear K policies on inner OOF, evaluate outer groups."""

import json
from pathlib import Path

import numpy as np

from temporalproof.data.source import DEFAULT_ARCHIVE, load_archive_records, sha256_file
from temporalproof.evaluation.budget_pilot import BUDGETS, prefix_fusion
from temporalproof.evaluation.budget_policy import write_new
from temporalproof.evaluation.metrics import ndcg_at_k, recall_at_k
from temporalproof.evaluation.nested_router import load_fold
from temporalproof.evaluation.pilot import read_rows
from temporalproof.evaluation.transfer_t1 import grouped_interval_at
from temporalproof.routing.budget import calibrate_penalty, fit_budget, shuffled_expectation
from temporalproof.routing.forest_budget import budget_decisions, fit_forest, predict_model
from temporalproof.training.nested_plan import load_plan

KINDS = ("full", "no_temporal", "generic")
CAPS = (25, 50)


def quality_rows(config, plan, name, records):
    outcomes, summary = load_fold(config, plan, name)
    root = Path(config.root) / name
    if sha256_file(root / "predictions.jsonl") != summary["predictions_sha256"]:
        raise ValueError("fold predictions changed")
    rows = read_rows(root / "predictions.jsonl")
    if [r["query_id"] for r in rows] != [r["query_id"] for r in outcomes]:
        raise ValueError("prediction/outcome coverage mismatch")
    quality, recalls = [], []
    for row, outcome in zip(rows, outcomes, strict=True):
        q = row["query_id"]
        fast = row["rankings"]["fast"]
        logits = {d: row["ce_logits"][str(d)] for d in fast[:100]}
        rankings = [prefix_fusion(fast, logits, k) for k in BUDGETS]
        gold = set(records[q].gold_docs_final_global)
        values = [ndcg_at_k(r, gold, 10) for r in rankings]
        if (
            rankings[-1] != row["rankings"]["global_fused"]
            or abs(values[-1] - outcome["quality"]["global_fused"]["ndcg_at_10"]) > 1e-12
        ):
            raise ValueError("full-prefix ranking/metric parity failed")
        quality.append(values)
        recalls.append([[recall_at_k(r, gold, k) for k in (10, 100, 300)] for r in rankings])
    return rows, np.array(quality), np.array(recalls), summary


def fit_models(config):
    plan = load_plan(config)
    records = {
        r.index: r
        for r in load_archive_records(DEFAULT_ARCHIVE)
        if r.index in set(plan["router_fit_ids"])
    }
    ids, features, quality, hashes = [], [], [], {}
    for i in range(config.inner_splits):
        name = f"inner{i}"
        rows, q, _, _ = quality_rows(config, plan, name, records)
        ids.extend(r["query_id"] for r in rows)
        features.extend(r["features"] for r in rows)
        quality.extend(q)
        hashes[name] = sha256_file(Path(config.root) / name / "summary.json")
    if len(ids) != len(plan["router_fit_ids"]) or set(ids) != set(plan["router_fit_ids"]):
        raise ValueError("inner OOF fit coverage mismatch")
    models = {}
    for algorithm, fit in (("ridge", fit_budget), ("forest", fit_forest)):
        for kind in KINDS:
            params = fit(features, quality, kind)
            model = {"algorithm": algorithm, "parameters": params}
            gains = predict_model(model, features)
            model["penalties"] = {str(cap): calibrate_penalty(gains, cap) for cap in CAPS}
            models[f"{algorithm}_{kind}"] = model
    artifact = {
        "models": models,
        "fit_queries": len(ids),
        "plan_sha256": config.plan_sha256,
        "inner_summary_sha256": hashes,
        "outer_outcomes_read": False,
    }
    path = Path(config.root) / "budget_fit/models.json"
    write_new(path, artifact)
    return {
        "fit_queries": len(ids),
        "models_sha256": sha256_file(path),
        "plan_sha256": config.plan_sha256,
        "inner_summary_sha256": hashes,
    }


def evaluate(config):
    plan = load_plan(config)
    root = Path(config.root)
    models = json.loads((root / "budget_fit/models.json").read_text())
    if models["plan_sha256"] != config.plan_sha256 or models["outer_outcomes_read"]:
        raise ValueError("router model scope mismatch")
    for name, digest in models["inner_summary_sha256"].items():
        if sha256_file(root / name / "summary.json") != digest:
            raise ValueError("inner training inputs changed after policy fit")
    summary = json.loads((root / "outer/summary.json").read_text())
    if (
        sha256_file(root / "budget_fit/models.json") != summary["budget_model_sha256"]
        or sha256_file(root / "outer/budget_decisions.jsonl") != summary["budget_decisions_sha256"]
    ):
        raise ValueError("outer did not use this frozen budget policy")
    saved = read_rows(root / "outer/budget_decisions.jsonl")
    predeep = read_rows(root / "outer/predeep.jsonl")
    ids = plan["outer_ids"]
    if [r["query_id"] for r in saved] != ids or [r["query_id"] for r in predeep] != ids:
        raise ValueError("pre-CE decision coverage mismatch")
    choices = budget_decisions(models, [r["features"] for r in predeep])
    for arm, values in choices.items():
        if values.tolist() != [r["choices"][arm] for r in saved]:
            raise ValueError("portable pre-CE decisions do not reproduce")
    records = {r.index: r for r in load_archive_records(DEFAULT_ARCHIVE) if r.index in set(ids)}
    rows, quality, recalls, _ = quality_rows(config, plan, "outer", records)
    if [r["features"] for r in rows] != [r["features"] for r in predeep]:
        raise ValueError("pre-deep features disagree with prediction trace")
    groups = [str(plan["group_of"][str(q)]) for q in ids]
    indices = np.arange(len(ids))
    per_query, arms = {}, {}
    for arm, choice in choices.items():
        selected = quality[indices, choice]
        random = shuffled_expectation(quality, choice)
        per_query[arm] = selected
        per_query[f"{arm}_random_expectation"] = random
        shuffled = quality[indices, np.random.default_rng(1729).permutation(choice)]
        arms[arm] = {
            "ndcg_at_10": float(selected.mean()),
            "mean_ce_pairs": float(np.array(BUDGETS)[choice].mean()),
            "pair_budget_drift": float(np.array(BUDGETS)[choice].mean())
            - int(arm.rsplit("_", 1)[1]),
            "k_histogram": np.bincount(choice, minlength=5).tolist(),
            "recall10_100_300": recalls[indices, choice].mean(axis=0).tolist(),
            "matched_histogram_random_expectation": float(random.mean()),
            "matched_histogram_seeded_shuffle": float(shuffled.mean()),
            "delta_vs_random": float((selected - random).mean()),
            "descriptive_group_interval_95_vs_random": grouped_interval_at(
                selected - random, groups, 1729, 2000, 0.95
            ),
        }
    fixed = {
        str(k): {
            "ndcg_at_10": float(quality[:, j].mean()),
            "mean_ce_pairs": k,
            "recall10_100_300": recalls[:, j].mean(axis=0).tolist(),
        }
        for j, k in enumerate(BUDGETS)
    }
    ablations = {}
    for cap in CAPS:
        candidate = f"forest_full_{cap}"
        for control in (f"ridge_full_{cap}", f"forest_no_temporal_{cap}", f"forest_generic_{cap}"):
            delta = per_query[candidate] - per_query[control]
            ablations[f"{candidate}_minus_{control}"] = {
                "delta": float(delta.mean()),
                "descriptive_group_interval_95": grouped_interval_at(
                    delta, groups, 1729, 2000, 0.95
                ),
                "matched_pairs": False,
                "matched_latency": False,
            }
    public = {
        "queries": len(ids),
        "groups": len(set(groups)),
        "plan_sha256": config.plan_sha256,
        "outer_summary_sha256": sha256_file(root / "outer/summary.json"),
        "models_sha256": summary["budget_model_sha256"],
        "arms": arms,
        "fixed": fixed,
        "descriptive_model_feature_contrasts": ablations,
        "selective_k_latency_measured": False,
    }
    write_new(root / "evaluation/summary.json", public)
    write_new(
        root / "evaluation/per_query.json",
        {"ids": ids, "groups": groups, "quality": {k: v.tolist() for k, v in per_query.items()}},
    )
    return public


def pooled_summary(configs):
    ids, groups, by_arm, folds = [], [], {}, {}
    for config in configs:
        root = Path(config.root)
        result = json.loads((root / "evaluation/summary.json").read_text())
        data = json.loads((root / "evaluation/per_query.json").read_text())
        if set(ids) & set(data["ids"]) or set(groups) & set(data["groups"]):
            raise ValueError("pooled outer queries/groups overlap")
        ids.extend(data["ids"])
        groups.extend(data["groups"])
        folds[str(config.outer_fold_index)] = result
        for arm, values in data["quality"].items():
            by_arm.setdefault(arm, []).extend(values)
    contrasts = {}
    for cap in CAPS:
        arm = f"forest_full_{cap}"
        for control in (f"ridge_full_{cap}", f"{arm}_random_expectation"):
            a, b = np.array(by_arm[arm]), np.array(by_arm[control])
            delta = a - b
            contrasts[f"{arm}_minus_{control}"] = {
                "delta": float(delta.mean()),
                "interval_level": 0.9875,
                "conditional_group_interval": grouped_interval_at(
                    delta, groups, 1729, 5000, 0.9875
                ),
                "gains_regressions_unchanged": [
                    int((delta > 1e-12).sum()),
                    int((delta < -1e-12).sum()),
                    int((abs(delta) <= 1e-12).sum()),
                ],
                "matched_latency": False,
                "candidate_mean_ce_pairs": sum(
                    f["arms"][arm]["mean_ce_pairs"] * f["queries"] for f in folds.values()
                )
                / len(ids),
                "control_mean_ce_pairs": sum(
                    f["arms"][arm if control.endswith("random_expectation") else control][
                        "mean_ce_pairs"
                    ]
                    * f["queries"]
                    for f in folds.values()
                )
                / len(ids),
            }
    return {
        "stage": "NC7_NESTED_NONLINEAR_GAIN_REPLICATION",
        "queries": len(ids),
        "groups": len(set(groups)),
        "folds": folds,
        "primary_pooled_development": contrasts,
        "scope": (
            "two additional train procedural outer folds, historically exposed data; "
            "conditional fixed-model CIs"
        ),
        "selective_k_latency_measured": False,
        "new_final_test_or_transfer_inference": False,
    }
