"""Retrospective train-only robustness of the unchanged M4.22 date gate."""

import argparse
import hashlib
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from temporalproof.data.source import sha256_file
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest, select_queries
from temporalproof.evaluation.baseline import _write_json, source_snapshot
from temporalproof.evaluation.pilot import read_rows, write_rows
from temporalproof.evaluation.qet_ablation import ALL_METRICS
from temporalproof.routing.cross_validation import grouped_interval
from temporalproof.routing.targets import training_groups

PINS = {
    "plan.json": "b79efcc5a9258d303b4a42c28eeeb09aebf056df644874a82bf54e9f6a0c7160",
    "train500_oof_per_query.jsonl": (
        "3831c119c60ff32846cd507c675ba5c1bea8f7e8f8e4d382a65ae87d792b3aa7"
    ),
    "remaining_train_frozen_per_query.jsonl": (
        "e65b2d60f94db9fec8d7439508bafc008f414efb4866521560ee39df3c0e5fbe"
    ),
}
SPLIT_SHA = "4aab958538041f019363a8ffcc5c5d15d030ebe408d869c17063bf9c3c566fa7"
CONFIRMATION_PLAN_SHA = "ff5f328c234ded9690bfc70cedae8a2ea0bb0f13c5633321079383982b0b1915"


def group_bucket(group: str) -> int:
    """Outcome-free diagnostic buckets; this does not refit a cross-validation model."""
    return int(hashlib.sha256(("M4.24:" + group).encode()).hexdigest(), 16) % 5


def group_sensitivity(values: Sequence[float], groups: Sequence[str]) -> dict:
    if len(values) != len(groups) or not values or not np.isfinite(values).all():
        raise ValueError("invalid grouped deltas")
    grouped = defaultdict(list)
    for group, value in zip(groups, values, strict=True):
        grouped[group].append(float(value))
    stats = {g: (len(v), sum(v)) for g, v in grouped.items()}
    count, total = len(values), float(sum(values))
    loo = [(total - s) / (count - n) for n, s in stats.values() if n < count]
    # These removals use outcomes only as an explicitly labeled influence diagnostic.
    positive = sorted((g for g, (_, s) in stats.items() if s > 0), key=lambda g: (-stats[g][1], g))
    removal = {}
    for k in (1, 3, 5):
        selected = positive[:k]
        remaining = count - sum(stats[g][0] for g in selected)
        removal[str(k)] = {
            "removed_groups": len(selected),
            "remaining_queries": remaining,
            "delta": (total - sum(stats[g][1] for g in selected)) / remaining
            if remaining
            else None,
        }
    return {
        "query_weighted_delta": total / count,
        "equal_group_weighted_delta": float(np.mean([s / n for n, s in stats.values()])),
        "group_count": len(stats),
        "positive_negative_zero_groups": [
            sum(s > 1e-12 for _, s in stats.values()),
            sum(s < -1e-12 for _, s in stats.values()),
            sum(abs(s) <= 1e-12 for _, s in stats.values()),
        ],
        "leave_one_group_out_range": [min(loo), max(loo)] if loo else None,
        "remove_largest_positive_group_sums": removal,
    }


def random_budget_control(gains: Sequence[float], calls: int, seed=1729, samples=2000):
    if not gains or not np.isfinite(gains).all() or not 0 <= calls <= len(gains):
        raise ValueError("invalid random routing budget")
    gains = np.asarray(gains, dtype=float)
    rng = np.random.default_rng(seed)
    deltas = np.array(
        [
            gains[rng.choice(len(gains), calls, replace=False)].sum() / len(gains)
            for _ in range(samples)
        ]
    )
    return {
        "calls": calls,
        "samples": samples,
        "expected_delta": float(calls / len(gains) * gains.mean()),
        "empirical_mean_delta": float(deltas.mean()),
        "random_policy_95_percent_range": np.quantile(deltas, [0.025, 0.975]).tolist(),
    }


def validate_rows(rows: Sequence[dict], expected: Sequence[int], groups: Mapping[int, str]):
    if [r["query_id"] for r in rows] != list(expected) or not set(expected) <= groups.keys():
        raise ValueError("cohort query selection differs from train protocol")
    for row in rows:
        if type(row["route"]) is not bool:
            raise ValueError("nonboolean route")
        selected = row["always"] if row["route"] else row["baseline"]
        for metric in ALL_METRICS:
            values = [row[m][metric] for m in ("baseline", "always", "gated")]
            if not np.isfinite(values).all() or not all(0 <= v <= 1 for v in values):
                raise ValueError("invalid quality metric")
            if row["gated"][metric] != selected[metric]:
                raise ValueError("gated outcome differs from fixed decision")
        if row["baseline"]["recall_at_100"] != row["always"]["recall_at_100"]:
            raise ValueError("candidate recall changed")


def summarize_cohort(rows, groups):
    names = [groups[r["query_id"]] for r in rows]
    result = {"queries": len(rows), "routed": sum(r["route"] for r in rows), "metrics": {}}
    for metric in ALL_METRICS:
        delta = [r["gated"][metric] - r["baseline"][metric] for r in rows]
        gains = [r["always"][metric] - r["baseline"][metric] for r in rows]
        result["metrics"][metric] = {
            **group_sensitivity(delta, names),
            "paired_group_95_interval": grouped_interval(delta, names, 1729, 2000),
            "matched_random_query_budget": random_budget_control(gains, result["routed"]),
        }
    buckets = []
    for bucket in range(5):
        selected = [r for r in rows if group_bucket(groups[r["query_id"]]) == bucket]
        buckets.append(
            {
                "bucket": bucket,
                "queries": len(selected),
                "groups": len({groups[r["query_id"]] for r in selected}),
                "routed": sum(r["route"] for r in selected),
                "ndcg_delta": float(
                    np.mean(
                        [r["gated"]["ndcg_at_10"] - r["baseline"]["ndcg_at_10"] for r in selected]
                    )
                )
                if selected
                else None,
            }
        )
    result["fixed_hash_buckets"] = buckets
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output exists")
    root = Path("artifacts/m4/date_gate_train_v1")
    for name, digest in PINS.items():
        if sha256_file(root / name) != digest:
            raise ValueError("M4.22 evidence changed")
    if sha256_file(DEFAULT_SPLIT) != SPLIT_SHA:
        raise ValueError("split changed")
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    groups = training_groups(split)
    confirmation = Path("artifacts/m4/confirmation_train_remaining_v1/plan.json")
    if sha256_file(confirmation) != CONFIRMATION_PLAN_SHA:
        raise ValueError("confirmation selection changed")
    ids = {
        "train500_oof": select_queries(split, "train", 500, 1729),
        "remaining_train_frozen": json.loads(confirmation.read_text())["confirmation_query_ids"],
    }
    if {groups[q] for q in ids["train500_oof"]} & {
        groups[q] for q in ids["remaining_train_frozen"]
    }:
        raise ValueError("cohort group overlap")
    args.output.mkdir(parents=True)
    plan = {
        "stage": "M4.24",
        "partition": "train",
        "source_pins": PINS,
        "split_sha256": SPLIT_SHA,
        "source_snapshot_sha256": source_snapshot(Path.cwd())["source_snapshot_sha256"],
        "cohort_query_counts": {name: len(selected) for name, selected in ids.items()},
        "primary_metric": "ndcg_at_10",
        "seed": 1729,
        "bootstrap_samples": 2000,
        "random_query_budget_samples": 2000,
        "hash_bucket_count": 5,
        "remove_largest_positive_group_counts": [1, 3, 5],
        "provenance": "retrospective robustness; validation-motivated fixed M4.22 gate",
        "new_fit": False,
        "validation_scored": False,
        "test_scored": False,
        "influence_removal_changes_policy": False,
    }
    _write_json(args.output / "plan.json", plan)
    summaries, details = {}, []
    for name, expected in ids.items():
        rows = read_rows(root / (name + "_per_query.jsonl"))
        validate_rows(rows, expected, groups)
        summaries[name] = summarize_cohort(rows, groups)
        for group in sorted({groups[r["query_id"]] for r in rows}):
            selected = [r for r in rows if groups[r["query_id"]] == group]
            details.append(
                {
                    "cohort": name,
                    "group": group,
                    "queries": len(selected),
                    "bucket": group_bucket(group),
                    "routed": sum(r["route"] for r in selected),
                    "ndcg_delta_sum": sum(
                        r["gated"]["ndcg_at_10"] - r["baseline"]["ndcg_at_10"] for r in selected
                    ),
                }
            )
    write_rows(args.output / "per_group.jsonl", details)
    result = {"plan": plan, "cohorts": summaries}
    _write_json(args.output / "summary.json", result)
    print(json.dumps({k: v["metrics"]["ndcg_at_10"] for k, v in summaries.items()}))


if __name__ == "__main__":
    main()
