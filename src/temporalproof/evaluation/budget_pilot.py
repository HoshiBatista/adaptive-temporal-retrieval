"""NC1-P: train-only OOF budget curves from immutable N1 logits; no model inference."""

import argparse
import json
from functools import reduce
from math import gcd
from pathlib import Path

import numpy as np

from temporalproof.data.source import DEFAULT_ARCHIVE, load_archive_records, sha256_file
from temporalproof.evaluation.metrics import ndcg_at_k, recall_at_k
from temporalproof.evaluation.nested_router import load_fold
from temporalproof.evaluation.pilot import read_rows
from temporalproof.evaluation.transfer_t1 import grouped_interval_at
from temporalproof.evaluation.var_ce import fused_scores
from temporalproof.training.nested_plan import NestedConfig, load_plan

BUDGETS = (0, 10, 25, 50, 100)
PROTOCOL = Path("docs/nc1_cached_budget_protocol.md")


def prefix_fusion(ranking, logits, k, alpha=0.25):
    if k not in BUDGETS or len(ranking) < 100 or len(set(ranking)) != len(ranking):
        raise ValueError("invalid budget/candidate ranking")
    if not 0 <= alpha <= 1:
        raise ValueError("invalid alpha")
    if set(logits) != set(ranking[:100]) or not np.isfinite(list(logits.values())).all():
        raise ValueError("complete finite head100 logits required")
    if not k:
        return list(ranking)
    head = ranking[:k]
    scores = fused_scores(head, [0] * k, {d: logits[d] for d in head}, alpha)
    return sorted(head, key=lambda d: -scores[d]) + list(ranking[k:])


def budget_oracle(quality, costs, mean_cap):
    """Exact gold-only multiple-choice knapsack bound, with total pair cap floor(n*cap)."""
    quality = np.asarray(quality, dtype=float)
    if quality.ndim != 2 or not quality.shape[0] or quality.shape[1] != len(costs):
        raise ValueError("invalid quality matrix")
    if not np.isfinite(quality).all() or len(set(costs)) != len(costs) or min(costs) != 0:
        raise ValueError("invalid quality/cost values")
    if any(type(c) is not int or c < 0 for c in costs) or mean_cap < 0:
        raise ValueError("nonnegative integer pair costs required")
    unit = reduce(gcd, costs)
    if not unit:
        return float(quality.max(axis=1).mean())
    capacity = int(len(quality) * min(mean_cap, max(costs))) // unit
    dp = np.full(capacity + 1, -np.inf)
    dp[0] = 0
    for row in quality:
        updated = np.full_like(dp, -np.inf)
        for value, cost in zip(row, costs, strict=True):
            c = cost // unit
            if c <= capacity:
                np.maximum(updated[c:], dp[: capacity + 1 - c] + value, out=updated[c:])
        dp = updated
    return float(dp.max() / len(quality))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/experiments/router_nested_cuda_v1.json")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output exists")
    config = NestedConfig.model_validate_json(args.config.read_text())
    plan = load_plan(config)
    by_id = {
        r.index: r
        for r in load_archive_records(DEFAULT_ARCHIVE)
        if r.index in set(plan["router_fit_ids"])
    }
    groups, matrix, recall10, recall100, hashes, seen = [], [], [], [], {}, []
    committed = json.loads(
        Path("experiments/results/router_nested_cuda_v1/manifest.json").read_text()
    )
    for i in range(config.inner_splits):
        name = f"inner{i}"
        root = Path(config.root) / name
        outcomes, summary = load_fold(config, plan, name)
        if sha256_file(root / "summary.json") != committed["upstream_summary_sha256"][name]:
            raise ValueError("N1 inner summary differs from committed manifest")
        predictions = root / "predictions.jsonl"
        if sha256_file(predictions) != summary["predictions_sha256"]:
            raise ValueError("N1 cached logits changed")
        rows = read_rows(predictions)
        if [r["query_id"] for r in rows] != [r["query_id"] for r in outcomes]:
            raise ValueError("OOF prediction coverage mismatch")
        for row, outcome in zip(rows, outcomes, strict=True):
            q = row["query_id"]
            if q not in by_id or q in seen:
                raise ValueError("not a unique router-fit train query")
            seen.append(q)
            fast = row["rankings"]["fast"]
            logits = {d: row["ce_logits"][str(d)] for d in fast[:100]}
            rankings = [prefix_fusion(fast, logits, k) for k in BUDGETS]
            gold = set(by_id[q].gold_docs_final_global)
            if rankings[-1] != row["rankings"]["global_fused"]:
                raise ValueError("K100 is not frozen N1 global_fused")
            values = [ndcg_at_k(r, gold, 10) for r in rankings]
            if abs(values[-1] - outcome["quality"]["global_fused"]["ndcg_at_10"]) > 1e-12:
                raise ValueError("N1 quality replay mismatch")
            matrix.append(values)
            recall10.append([recall_at_k(r, gold, 10) for r in rankings])
            recall100.append([recall_at_k(r, gold, 100) for r in rankings])
            groups.append(plan["group_of"][str(q)])
        hashes[name] = {
            "summary": sha256_file(root / "summary.json"),
            "predictions": sha256_file(predictions),
        }
    if set(seen) != set(plan["router_fit_ids"]):
        raise ValueError("incomplete router-fit partition")
    a = np.asarray(matrix)
    results = {}
    for j, k in enumerate(BUDGETS):
        delta = a[:, j] - a[:, 0]
        results[str(k)] = {
            "mean_ce_pairs": k,
            "ndcg_at_10": float(a[:, j].mean()),
            "recall_at_10": float(np.asarray(recall10)[:, j].mean()),
            "recall_at_100": float(np.asarray(recall100)[:, j].mean()),
            "delta_vs_fast": float(delta.mean()),
            "descriptive_group_interval_95": grouped_interval_at(delta, groups, 1729, 2000, 0.95),
            "gains_regressions_unchanged": [
                int((delta > 1e-12).sum()),
                int((delta < -1e-12).sum()),
                int((abs(delta) <= 1e-12).sum()),
            ],
        }
    oracle = {}
    for cap in (25, 50):
        fixed = max(v["ndcg_at_10"] for k, v in results.items() if int(k) <= cap)
        upper = budget_oracle(a, BUDGETS, cap)
        oracle[str(cap)] = {
            "mean_pair_cap": cap,
            "best_feasible_fixed": fixed,
            "gold_only_upper_bound": upper,
            "headroom": upper - fixed,
        }
    output = {
        "stage": "NC1_CACHED_BUDGET_PILOT",
        "scope": "historically observed inner OOF train development, not new independent evidence",
        "queries": len(seen),
        "groups": len(set(groups)),
        "budgets": BUDGETS,
        "alpha": 0.25,
        "protocol_sha256": sha256_file(PROTOCOL),
        "plan_sha256": config.plan_sha256,
        "inputs": hashes,
        "new_model_inference": False,
        "outer_outcomes_read": False,
        "validation_test_transfer_outcomes_read": False,
        "selective_k_latency_measured": False,
        "fixed_budgets": results,
        "offline_oracle": oracle,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(output, f, indent=2)
        f.write("\n")
    print(json.dumps({"fixed": results, "oracle": oracle}, indent=2))


if __name__ == "__main__":
    main()
