"""R2b-A: one-epoch ablations of the negative policy against a retrained control.

Each ablation run is a normal `dense_finetune` run whose config differs from the control
only in the declared fields. All runs stop after epoch 1 of the same 3-epoch schedule.
Contrasts are paired on validation queries with group bootstrap intervals at 95% and at
the Bonferroni level for the ablation family.
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest
from temporalproof.data.timelyqa import DatasetError
from temporalproof.evaluation.transfer_t1 import grouped_interval_at

ABLATIONS = {
    "a1_no_siblings": {"sibling_negatives", "rank_negatives"},
    "a2_no_lexical": {"sibling_negatives", "rank_negatives"},
    "a3_in_batch_only": {"sibling_negatives", "rank_negatives"},
    "a4_no_alias_protection": {"alias_protection"},
}
ARMS = ("e5_ft_dense", "e5_ft_hybrid")
METRICS = ("ndcg_at_10", "recall_at_100")
SEED, SAMPLES = 1729, 2000
R2B_EPOCH1_INTERNAL_DEV = 0.2969  # full_v3 epoch-1 selection metric, 4 decimals


def load_run(path: Path) -> tuple[dict, dict[int, dict]]:
    summary = json.loads((path / "summary.json").read_text())
    if summary.get("stage") != "R2b" or summary.get("smoke"):
        raise DatasetError(f"{path} is not a completed non-smoke R2b run")
    if summary["config"].get("stop_after_epoch") != 1 or summary["selected_epoch"] != 1:
        raise DatasetError(f"{path} is not a one-epoch ablation run")
    rows = [json.loads(line) for line in (path / "validation_per_query.jsonl").open()]
    return summary, {int(r["query_id"]): r for r in rows}


def changed_fields(control: dict, other: dict) -> set[str]:
    return {k for k in control.keys() | other.keys() if control.get(k) != other.get(k)}


def contrast(candidate, control, labels, family_size: int) -> dict:
    delta = np.asarray(candidate) - np.asarray(control)
    level = 1 - 0.05 / family_size
    return {
        "control": float(np.mean(control)),
        "candidate": float(np.mean(candidate)),
        "delta": float(delta.mean()),
        "interval_95": grouped_interval_at(delta, labels, SEED, SAMPLES, 0.95),
        f"interval_{level:.4f}": grouped_interval_at(delta, labels, SEED, SAMPLES, level),
        "gains_regressions_unchanged": [
            int((delta > 1e-12).sum()),
            int((delta < -1e-12).sum()),
            int((np.abs(delta) <= 1e-12).sum()),
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True, help="directory with a0..a4 runs")
    parser.add_argument("--output", type=Path, required=True, help="new JSON path")
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    args = parser.parse_args(argv)
    split = SplitManifest.model_validate_json(args.split.read_text())
    groups = {q: f"validation:{min(g)}" for g in split.groups["validation"] for q in g}
    control_summary, control_rows = load_run(args.runs / "a0_control")
    ids = sorted(control_rows)
    labels = [groups[q] for q in ids]
    results = {}
    for name, allowed in ABLATIONS.items():
        summary, rows = load_run(args.runs / name)
        changed = changed_fields(control_summary["config"], summary["config"])
        if not changed or not changed <= allowed:
            raise DatasetError(f"{name} changes {sorted(changed)}, allowed {sorted(allowed)}")
        if sorted(rows) != ids:
            raise DatasetError(f"{name} scored different validation queries")
        results[name] = {
            "changed_config": {k: summary["config"].get(k) for k in sorted(changed)},
            "internal_dev_dense_ndcg_at_10": summary["epochs"][1]["internal_dev_dense_ndcg_at_10"],
            "contrasts": {
                f"{arm}.{metric}": contrast(
                    [rows[q][arm][metric] for q in ids],
                    [control_rows[q][arm][metric] for q in ids],
                    labels,
                    len(ABLATIONS),
                )
                for arm in ARMS
                for metric in METRICS
            },
        }
    control_dev = control_summary["epochs"][1]["internal_dev_dense_ndcg_at_10"]
    output = {
        "stage": "R2b-A",
        "control_config": control_summary["config"],
        "control_internal_dev_epoch1": control_dev,
        "r2b_full_v3_internal_dev_epoch1": R2B_EPOCH1_INTERNAL_DEV,
        "control_validation_means": {
            arm: {m: float(np.mean([control_rows[q][arm][m] for q in ids])) for m in METRICS}
            for arm in ARMS
        },
        "family_size": len(ABLATIONS),
        "validation_query_count": len(ids),
        "ablations": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2, sort_keys=True)
        stream.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
