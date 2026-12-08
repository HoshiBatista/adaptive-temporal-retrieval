"""NC2-P development replay, with outer decisions saved before outcome access."""

import argparse
import json
from pathlib import Path

import numpy as np

from temporalproof.data.source import DEFAULT_ARCHIVE, load_archive_records, sha256_file
from temporalproof.evaluation.baseline import source_snapshot
from temporalproof.evaluation.budget_pilot import BUDGETS, prefix_fusion
from temporalproof.evaluation.metrics import ndcg_at_k, recall_at_k
from temporalproof.evaluation.nested_router import load_fold
from temporalproof.evaluation.pilot import read_rows
from temporalproof.evaluation.transfer_t1 import grouped_interval_at
from temporalproof.routing.budget import (
    calibrate_penalty,
    choose_budget,
    fit_budget,
    predict_gains,
    shuffled_expectation,
)
from temporalproof.training.nested_plan import NestedConfig, load_plan

PROTOCOL = Path("docs/nc2_budget_protocol.md")
KINDS = ("full", "no_temporal", "generic")
CAPS = (25, 50)


def write_new(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def cached_fold(config, plan, name, records):
    outcomes, summary = load_fold(config, plan, name)
    root = Path(config.root) / name
    committed = json.loads(
        Path("experiments/results/router_nested_cuda_v1/manifest.json").read_text()
    )
    if sha256_file(root / "summary.json") != committed["upstream_summary_sha256"][name]:
        raise ValueError("committed N1 summary mismatch")
    if sha256_file(root / "predictions.jsonl") != summary["predictions_sha256"]:
        raise ValueError("prediction cache changed")
    rows = read_rows(root / "predictions.jsonl")
    if [r["query_id"] for r in rows] != [r["query_id"] for r in outcomes]:
        raise ValueError("prediction partition mismatch")
    qualities, recalls10, recalls100 = [], [], []
    for row, outcome in zip(rows, outcomes, strict=True):
        fast = row["rankings"]["fast"]
        logits = {d: row["ce_logits"][str(d)] for d in fast[:100]}
        rankings = [prefix_fusion(fast, logits, k) for k in BUDGETS]
        gold = set(records[row["query_id"]].gold_docs_final_global)
        values = [ndcg_at_k(r, gold, 10) for r in rankings]
        if (
            rankings[-1] != row["rankings"]["global_fused"]
            or abs(values[-1] - outcome["quality"]["global_fused"]["ndcg_at_10"]) > 1e-12
            or abs(values[0] - outcome["quality"]["fast"]["ndcg_at_10"]) > 1e-12
        ):
            raise ValueError("N1 rank/quality parity failed")
        qualities.append(values)
        recalls10.append([recall_at_k(r, gold, 10) for r in rankings])
        recalls100.append([recall_at_k(r, gold, 100) for r in rankings])
    return rows, np.array(qualities), np.array(recalls10), np.array(recalls100)


def fit(config, plan, root):
    if root.exists():
        raise ValueError("fit output already exists")
    fit_ids = set(plan["router_fit_ids"])
    records = {r.index: r for r in load_archive_records(DEFAULT_ARCHIVE) if r.index in fit_ids}
    features, quality, ids, hashes = [], [], [], {}
    for i in range(config.inner_splits):
        name = f"inner{i}"
        rows, q, _, _ = cached_fold(config, plan, name, records)
        features.extend(r["features"] for r in rows)
        quality.extend(q)
        ids.extend(r["query_id"] for r in rows)
        hashes[name] = sha256_file(Path(config.root) / name / "summary.json")
    if len(ids) != len(fit_ids) or set(ids) != fit_ids:
        raise ValueError("inner OOF coverage mismatch")
    predeep = Path(config.root) / "outer/predeep.jsonl"
    outer = read_rows(predeep)
    if [r["query_id"] for r in outer] != plan["outer_ids"]:
        raise ValueError("outer predeep partition mismatch")
    models, choices = {}, {}
    for kind in KINDS:
        model = fit_budget(features, quality, kind)
        gains = predict_gains(model, features)
        model["penalties"] = {str(cap): calibrate_penalty(gains, cap) for cap in CAPS}
        models[kind] = model
        outer_gains = predict_gains(model, [r["features"] for r in outer])
        for cap in CAPS:
            choices[f"{kind}_{cap}"] = choose_budget(
                outer_gains, model["penalties"][str(cap)]
            ).tolist()
    write_new(
        root / "fit.json",
        {
            "protocol_sha256": sha256_file(PROTOCOL),
            "source_snapshot_sha256": source_snapshot(Path.cwd())["source_snapshot_sha256"],
            "plan_sha256": config.plan_sha256,
            "inner_summary_sha256": hashes,
            "outer_predeep_sha256": sha256_file(predeep),
            "outer_outcomes_read": False,
            "fit_queries": len(ids),
            "models": models,
            "outer_ids": plan["outer_ids"],
            "choices": choices,
        },
    )
    print(json.dumps({"fit_queries": len(ids), "outer_decisions_saved": len(outer)}))


def evaluate(config, plan, root, output):
    if output.exists():
        raise ValueError("evaluation output already exists")
    path = root / "fit.json"
    frozen = json.loads(path.read_text())
    if (
        frozen["protocol_sha256"] != sha256_file(PROTOCOL)
        or frozen["source_snapshot_sha256"] != source_snapshot(Path.cwd())["source_snapshot_sha256"]
        or frozen["plan_sha256"] != config.plan_sha256
        or frozen["outer_outcomes_read"]
        or frozen["outer_ids"] != plan["outer_ids"]
        or frozen["outer_predeep_sha256"] != sha256_file(Path(config.root) / "outer/predeep.jsonl")
    ):
        raise ValueError("frozen fit/provenance changed")
    for name, digest in frozen["inner_summary_sha256"].items():
        if digest != sha256_file(Path(config.root) / name / "summary.json"):
            raise ValueError("training provenance changed")
    predeep = read_rows(Path(config.root) / "outer/predeep.jsonl")
    for key, choices in frozen["choices"].items():
        kind, cap = key.rsplit("_", 1)
        model = frozen["models"][kind]
        expected = choose_budget(
            predict_gains(model, [r["features"] for r in predeep]), model["penalties"][cap]
        )
        if choices != expected.tolist():
            raise ValueError("saved decisions mismatch")
    records = {
        r.index: r
        for r in load_archive_records(DEFAULT_ARCHIVE)
        if r.index in set(plan["outer_ids"])
    }
    rows, q, r10, r100 = cached_fold(config, plan, "outer", records)
    if [r["features"] for r in rows] != [r["features"] for r in predeep]:
        raise ValueError("predeep features disagree with pinned predictions")
    groups = [plan["group_of"][str(r["query_id"])] for r in rows]
    fixed = {
        str(k): {
            "ndcg_at_10": float(q[:, j].mean()),
            "recall_at_10": float(r10[:, j].mean()),
            "recall_at_100": float(r100[:, j].mean()),
            "mean_ce_pairs": k,
        }
        for j, k in enumerate(BUDGETS)
    }
    policies = {}
    selected_rows = {}
    for key, choice in frozen["choices"].items():
        choice = np.array(choice)
        ix = np.arange(len(choice))
        selected = q[ix, choice]
        selected_rows[key] = selected
        expected = shuffled_expectation(q, choice)
        shuffled = q[ix, np.random.default_rng(1729).permutation(choice)]
        cap = int(key.rsplit("_", 1)[1])
        mean_pairs = float(np.array(BUDGETS)[choice].mean())
        policies[key] = {
            "ndcg_at_10": float(selected.mean()),
            "recall_at_10": float(r10[ix, choice].mean()),
            "recall_at_100": float(r100[ix, choice].mean()),
            "mean_ce_pairs": mean_pairs,
            "cap": cap,
            "pair_budget_drift": mean_pairs - cap,
            "delta_vs_fixed_nominal_cap_descriptive": float(
                (selected - q[:, BUDGETS.index(cap)]).mean()
            ),
            "k_histogram": dict(
                zip(map(str, BUDGETS), np.bincount(choice, minlength=5).tolist(), strict=True)
            ),
            "matched_histogram_random_expectation": float(expected.mean()),
            "matched_histogram_seeded_shuffle": float(shuffled.mean()),
            "delta_vs_histogram_expectation": float((selected - expected).mean()),
            "interval": grouped_interval_at(
                selected - expected, groups, 1729, 2000, 0.975 if key.startswith("full_") else 0.95
            ),
            "interval_level": 0.975 if key.startswith("full_") else 0.95,
        }
    ablations = {}
    for cap in CAPS:
        for kind in KINDS[1:]:
            delta = selected_rows[f"full_{cap}"] - selected_rows[f"{kind}_{cap}"]
            ablations[f"full_minus_{kind}_{cap}"] = {
                "delta": float(delta.mean()),
                "descriptive_interval_95": grouped_interval_at(delta, groups, 1729, 2000, 0.95),
                "cost_matched": False,
            }
    result = {
        "stage": "NC2_LEARNED_BUDGET_DEVELOPMENT",
        "scope": "historically observed outer408; not fresh independent confirmation",
        "fit_sha256": sha256_file(path),
        "source_snapshot_sha256": frozen["source_snapshot_sha256"],
        "protocol_sha256": frozen["protocol_sha256"],
        "plan_sha256": config.plan_sha256,
        "inputs": {
            **frozen["inner_summary_sha256"],
            "outer": sha256_file(Path(config.root) / "outer/summary.json"),
            "outer_predeep": frozen["outer_predeep_sha256"],
        },
        "queries": len(rows),
        "groups": len(set(groups)),
        "fit_queries": frozen["fit_queries"],
        "budgets": BUDGETS,
        "alpha": 0.25,
        "seed": 1729,
        "validation_test_transfer_outcomes_read": False,
        "selective_k_latency_measured": False,
        "fixed": fixed,
        "uniform_random_k_expectation": float(q.mean()),
        "uniform_random_k_mean_pairs": float(np.mean(BUDGETS)),
        "policies": policies,
        "ablations": ablations,
    }
    write_new(output, result)
    print(json.dumps({"fixed": fixed, "policies": policies}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=("fit", "evaluate"))
    parser.add_argument("--root", type=Path, default=Path("artifacts/nc2_budget_v1"))
    parser.add_argument(
        "--output", type=Path, default=Path("experiments/results/nc2_budget_v1.json")
    )
    args = parser.parse_args()
    config = NestedConfig.model_validate_json(
        Path("configs/experiments/router_nested_cuda_v1.json").read_text()
    )
    plan = load_plan(config)
    if args.phase == "fit":
        fit(config, plan, args.root)
    else:
        evaluate(config, plan, args.root, args.output)


if __name__ == "__main__":
    main()
