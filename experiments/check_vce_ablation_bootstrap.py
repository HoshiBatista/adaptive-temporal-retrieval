"""Post-hoc Monte Carlo sensitivity; preserve the predeclared 2000-draw decisions."""

import argparse
import json
from pathlib import Path

from temporalproof.data.source import sha256_file
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest
from temporalproof.evaluation.pilot import read_rows
from temporalproof.evaluation.transfer_t1 import grouped_interval_at


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads((args.run / "summary.json").read_text())
    ids = summary["plan"]["selected_dev_ids"]
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    groups = {q: f"train:{min(g)}" for g in split.groups["train"] for q in g}
    labels = [groups[q] for q in ids]
    control = read_rows(args.run / "real_only/per_query.jsonl")
    metric = "var_ce_a0.25_ndcg_at_10"
    result = {
        "source_summary_sha256": sha256_file(args.run / "summary.json"),
        "scope": (
            "post-hoc bootstrap-draw sensitivity, not new model evaluation or primary selection"
        ),
        "samples": 20000,
        "seed": 1729,
        "level": 1 - 0.05 / 3,
        "comparisons": {},
    }
    assert [r["query_id"] for r in control] == ids
    for policy in ("date_only", "duration_only", "mixed"):
        candidate = read_rows(args.run / policy / "per_query.jsonl")
        assert [r["query_id"] for r in candidate] == ids
        delta = [b[metric] - a[metric] for a, b in zip(control, candidate, strict=True)]
        result["comparisons"][policy] = {
            "declared_2000_interval": summary["contrasts_vs_real_only"][policy][metric][
                "family_interval"
            ],
            "sensitivity_20000_interval": grouped_interval_at(
                delta, labels, 1729, 20000, 1 - 0.05 / 3
            ),
        }
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
