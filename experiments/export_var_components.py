"""CPU replay saved component predictions and export aggregate-only train diagnostics."""

import argparse
import json
from pathlib import Path

import numpy as np

from temporalproof.data.source import sha256_file
from temporalproof.evaluation.metrics import ndcg_at_k, recall_at_k
from temporalproof.evaluation.pilot import read_rows
from temporalproof.evaluation.var_components import (
    ComponentConfig,
    component_rankings,
    load_inputs,
    paired_summary,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("output exists")
    config = ComponentConfig.model_validate_json(args.config.read_text())
    ids, by_id, _, _, groups, _, reference, _, structures = load_inputs(config)
    root = Path("artifacts/cuda_20261201")
    summaries = {}
    for phase, run in [("errors", "var_errors_v1"), ("ablation", "var_components_v1")]:
        folder = root / run
        s = json.loads((folder / "summary.json").read_text())
        plan = json.loads((folder / "plan.json").read_text())
        if (
            s["config_sha256"] != sha256_file(args.config)
            or plan["config_sha256"] != s["config_sha256"]
        ):
            raise ValueError("config mismatch")
        if (
            s["validation_transfer_test_scored"]
            or not s["no_fit"]
            or plan["source"]["source_snapshot_sha256"] != s["source_snapshot_sha256"]
        ):
            raise ValueError("provenance mismatch")
        if plan["protocol_sha256"] != sha256_file(Path("docs/var_components_protocol.md")):
            raise ValueError("protocol changed")
        rows = read_rows(folder / "per_query.jsonl")
        if [r["query_id"] for r in rows] != ids:
            raise ValueError("query IDs drifted")
        if phase == "errors":
            for row in rows:
                q = row["query_id"]
                expected = ndcg_at_k(reference[q]["0.25"], set(by_id[q].gold_docs_final_global), 10)
                if abs(expected - row["var_ndcg_at_10"]) > 1e-12:
                    raise ValueError("cached error outcome replay failed")
        else:
            predictions = read_rows(folder / "predictions.jsonl")
            if [r["query_id"] for r in predictions] != ids:
                raise ValueError("prediction IDs drifted")
            recall_rows = []
            for pred, row in zip(predictions, rows, strict=True):
                q = pred["query_id"]
                head, labels, _ = structures[q]
                ce = {int(d): v for d, v in pred["full_head_ce"].items()}
                replay = component_rankings(
                    head,
                    labels,
                    ce,
                    alpha=config.alpha,
                    touch_top=config.touch_top,
                    min_size=config.min_family_size,
                )
                gold = set(by_id[q].gold_docs_final_global)
                recall_row = {
                    name: recall_at_k(ranking, gold, 10)
                    for name, ranking in pred["rankings"].items()
                }
                recall_row["independent_family_fused"] = recall_at_k(reference[q]["0.25"], gold, 10)
                recall_row["shuffled_family_fused"] = float(
                    np.mean([recall_at_k(ranking, gold, 10) for ranking in pred["shuffled_heads"]])
                )
                recall_rows.append(recall_row)
                for name, ranking in pred["rankings"].items():
                    if set(ranking[:100]) != set(head):
                        raise ValueError("top100 candidate membership changed")
                    if (
                        replay[name] != ranking[: config.family_depth]
                        or abs(ndcg_at_k(ranking, gold, 10) - row[name]) > 1e-12
                    ):
                        raise ValueError("component rank/metric replay failed")
                if len(pred["shuffled_heads"]) != config.shuffle_replicates:
                    raise ValueError("missing shuffle replicates")
                value = np.mean([ndcg_at_k(r, gold, 10) for r in pred["shuffled_heads"]])
                if abs(value - row["shuffled_family_fused"]) > 1e-12:
                    raise ValueError("shuffle metric replay failed")
            for name, value in s["means"].items():
                if abs(np.mean([r[name] for r in rows]) - value) > 1e-12:
                    raise ValueError("aggregate metric replay failed")
            for name, (candidate, control) in config.primary_contrasts.items():
                paired = paired_summary(
                    [r[candidate] - r[control] for r in rows],
                    [groups[r["query_id"]] for r in rows],
                    config,
                    1 - 0.05 / len(config.primary_contrasts),
                )
                if paired != {k: s["contrasts"][name][k] for k in paired}:
                    raise ValueError("paired bootstrap replay failed")
        evidence = {
            "summary": s,
            "source_summary_sha256": sha256_file(folder / "summary.json"),
            "plan_sha256": sha256_file(folder / "plan.json"),
            "per_query_sha256": sha256_file(folder / "per_query.jsonl"),
            "cpu_replayed": True,
        }
        if phase == "ablation":
            evidence["predictions_sha256"] = sha256_file(folder / "predictions.jsonl")
            evidence["secondary_recall"] = {
                "definition": "binary published positives; nonjudged relevance is unknown",
                "recall_at_10_means": {
                    name: float(np.mean([row[name] for row in recall_rows]))
                    for name in recall_rows[0]
                },
                "recall_at_100": float(
                    np.mean(
                        [
                            recall_at_k(
                                pred["rankings"]["fast"],
                                set(by_id[pred["query_id"]].gold_docs_final_global),
                                100,
                            )
                            for pred in predictions
                        ]
                    )
                ),
                "recall_at_300": float(
                    np.mean(
                        [
                            recall_at_k(
                                pred["rankings"]["fast"],
                                set(by_id[pred["query_id"]].gold_docs_final_global),
                                300,
                            )
                            for pred in predictions
                        ]
                    )
                ),
                "all_arms_top100_membership_identical": True,
                "scope": "secondary CPU analysis of saved training predictions, no added inference",
            }
        evidence["exporter_sha256"] = sha256_file(Path(__file__))
        summaries[phase] = evidence
    args.output_dir.mkdir(parents=True)
    for phase, data in summaries.items():
        (args.output_dir / (phase + ".json")).write_text(
            json.dumps(data, indent=2, sort_keys=True) + "\n"
        )
    print("CPU replay passed:190 queries; component metrics/intervals verified; aggregate exports")


if __name__ == "__main__":
    main()
