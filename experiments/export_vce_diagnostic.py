"""Export paired internal-dev VCE diagnosis without text, model scores or ranks."""

import argparse
import json
from pathlib import Path

from temporalproof.data.source import sha256_file
from temporalproof.evaluation.baseline import source_snapshot
from temporalproof.evaluation.pilot import read_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads((args.run / "summary.json").read_text())
    if (
        summary["plan"]["source_snapshot_sha256"]
        != source_snapshot(Path.cwd())["source_snapshot_sha256"]
    ):
        raise ValueError("source changed since diagnostic")
    rows = read_rows(args.run / "per_query.jsonl")
    if [r["query_id"] for r in rows] != summary["plan"]["selected_query_ids"]:
        raise ValueError("query evidence changed")
    delta = sorted(
        (r["vce"]["var_ce_a0.25_ndcg_at_10"] - r["r3"]["var_ce_a0.25_ndcg_at_10"], r["query_id"])
        for r in rows
    )
    predictions = {
        (r["model"], r["query_id"]): r for r in read_rows(args.run / "predictions.jsonl")
    }
    mixed = {
        r["query_id"] for r in read_rows(args.run / "families.jsonl") if r["source_records"] > 1
    }
    exploratory = {
        "alpha025_rank_change": 0,
        "pure_order_same_but_alpha025_changed": 0,
        "regression_pure_order_same": 0,
        "regression_mixed_families": 0,
        "regression_single_source_families": 0,
    }
    for row in rows:
        q = row["query_id"]
        a, b = predictions["r3", q]["rankings"], predictions["vce", q]["rankings"]
        changed, same_pure = a["0.25"] != b["0.25"], a["1.0"] == b["1.0"]
        worse = row["vce"]["var_ce_a0.25_ndcg_at_10"] < row["r3"]["var_ce_a0.25_ndcg_at_10"] - 1e-12
        exploratory["alpha025_rank_change"] += changed
        exploratory["pure_order_same_but_alpha025_changed"] += same_pure and changed
        exploratory["regression_pure_order_same"] += same_pure and worse
        exploratory["regression_mixed_families"] += worse and q in mixed
        exploratory["regression_single_source_families"] += worse and q not in mixed
    public = {
        "summary": summary,
        "posthoc_rank_and_family_counts": exploratory,
        "posthoc_scope": (
            "exploratory counts from saved ranks; not a causal explanation or policy selection"
        ),
        "evidence_sha256": {
            name: sha256_file(args.run / name)
            for name in (
                "plan.json",
                "families.jsonl",
                "predictions.jsonl",
                "per_query.jsonl",
                "summary.json",
            )
        },
        "examples": {
            "largest_regressions": [{"query_id": q, "delta": d} for d, q in delta[:3]],
            "largest_gains": [{"query_id": q, "delta": d} for d, q in delta[-3:][::-1]],
        },
        "interpretation": (
            "retrospective paired train-development diagnosis; no VCE adoption or held-out claim"
        ),
    }
    with args.output.open("x") as stream:
        json.dump(public, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
