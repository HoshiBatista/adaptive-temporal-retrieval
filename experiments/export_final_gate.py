"""Export the frozen M4.26 final-test result without post-outcome selection."""

import argparse
import json
from pathlib import Path

from temporalproof.data.source import sha256_file
from temporalproof.data.splits import DEFAULT_SPLIT, SplitManifest
from temporalproof.evaluation.baseline import source_snapshot
from temporalproof.evaluation.live_gate import (
    PROTOCOL,
    PROTOCOL_SHA,
    evaluation_selection,
    load_protocol,
)
from temporalproof.evaluation.pilot import read_rows
from temporalproof.routing.cross_validation import grouped_interval


def timing_contrasts(root, ids):
    rows = read_rows(root / "timings.jsonl")
    values = {(r["query_id"], r["mode"]): r for r in rows}
    if len(values) != 3 * len(ids) or len(rows) != len(values):
        raise ValueError("timing selection differs")
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    protocol = load_protocol(PROTOCOL)
    selected, groups = evaluation_selection(split, protocol["fit_query_ids"], [], final_test=True)
    if ids != selected:
        raise ValueError("timings do not cover exact final-test IDs")
    result = {}
    for control in ("hybrid", "always"):
        result["gated_minus_" + control] = {}
        for scope in ("total_ms", "postprocessing_ms"):
            delta = [values[q, "gated"][scope] - values[q, control][scope] for q in ids]
            result["gated_minus_" + control][scope] = {
                "mean_delta_ms": sum(delta) / len(delta),
                "paired_group_95_interval": grouped_interval(
                    delta, [groups[q] for q in ids], 1729, 2000
                ),
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mlflow", action="store_true")
    args = parser.parse_args()
    files = ("plan.json", "predictions.jsonl", "per_query.jsonl", "summary.json")
    hashes = {name: sha256_file(args.run / name) for name in files}
    for name, digest in hashes.items():
        if sha256_file(args.replay / name) != digest:
            raise ValueError(f"final-test replay differs: {name}")
    summary = json.loads((args.run / "summary.json").read_text())
    if (
        summary["plan"]["source_snapshot_sha256"]
        != source_snapshot(Path.cwd())["source_snapshot_sha256"]
    ):
        raise ValueError("source changed since collection")
    if summary["plan"]["protocol_sha256"] != PROTOCOL_SHA:
        raise ValueError("comparison protocol mismatch")
    protocol = load_protocol(PROTOCOL)
    split = SplitManifest.model_validate_json(DEFAULT_SPLIT.read_text())
    ids, _ = evaluation_selection(split, protocol["fit_query_ids"], [], final_test=True)
    if (
        summary["plan"]["selected_query_ids"] != ids
        or summary["plan"]["stage"] != "M4.26"
        or summary["plan"]["partition"] != "test"
        or not summary["plan"]["test_evaluated"]
    ):
        raise ValueError("aggregate must contain complete frozen final test")
    rows = read_rows(args.run / "per_query.jsonl")
    if [r["query_id"] for r in rows] != ids:
        raise ValueError("per-query outcomes do not cover exact final test")
    deltas = sorted(
        (r["gated"]["ndcg_at_10"] - r["baseline"]["ndcg_at_10"], r["query_id"]) for r in rows
    )
    public = {
        "summary": summary,
        "byte_identical_files_sha256": hashes,
        "comparison_protocol_sha256": PROTOCOL_SHA,
        "comparison_protocol": protocol,
        "timing": json.loads((args.run / "timing.json").read_text()),
        "replay_timing": json.loads((args.replay / "timing.json").read_text()),
        "scope": "all447 final-test queries; fixed M4.25 protocol; no post-test tuning",
        "examples": {
            "largest_gains": [{"query_id": q, "ndcg_delta": d} for d, q in deltas[-3:][::-1]],
            "largest_regressions": [{"query_id": q, "ndcg_delta": d} for d, q in deltas[:3]],
        },
        "reuse_boundary": (
            "test outcomes are now observed; "
            "future model changes require new independent evaluation"
        ),
        "timing_contrasts": timing_contrasts(args.run, summary["plan"]["selected_query_ids"]),
        "replay_timing_contrasts": timing_contrasts(
            args.replay, summary["plan"]["selected_query_ids"]
        ),
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(public, stream, sort_keys=True, indent=2)
        stream.write("\n")
    if args.mlflow:
        from temporalproof.tracking.local import DEFAULT_STORE, EXPERIMENT, local_client

        client = local_client()
        experiment = client.get_experiment_by_name(EXPERIMENT)
        uri = (DEFAULT_STORE / "artifacts" / EXPERIMENT).resolve().as_uri()
        if experiment is None or experiment.artifact_location != uri:
            raise ValueError("existing local artifact store required")
        rid = client.create_run(
            experiment.experiment_id,
            tags={
                "mlflow.runName": "M4_26_frozen_protocol_final_test447",
                "temporalproof.phase": "M4_26",
            },
        ).info.run_id
        try:
            client.log_param(rid, "comparison_protocol_sha256", PROTOCOL_SHA)
            client.log_param(rid, "scope", public["scope"])
            client.log_param(rid, "test_query_count", summary["query_count"])
            client.log_param(rid, "test_group_count", summary["plan"]["group_count"])
            client.log_metric(rid, "routed_queries", summary["routed_queries"])
            client.log_metric(rid, "route_fraction", summary["route_fraction"])
            client.log_metric(
                rid, "primary_positive_interval", float(summary["positive_hybrid_interval"])
            )
            for method, metrics in summary["method_means"].items():
                for metric, value in metrics.items():
                    client.log_metric(rid, method + "." + metric, value)
            for mode, values in public["timing"]["methods"].items():
                for metric in ("mean_ms", "p50_ms", "p95_ms"):
                    client.log_metric(rid, mode + ".total." + metric, values["total_ms"][metric])
            for comparison, metrics in summary["metrics"].items():
                client.log_metric(rid, comparison + ".ndcg_delta", metrics["ndcg_at_10"]["delta"])
            client.log_artifact(rid, str(args.output), artifact_path="analysis")
            client.set_terminated(rid, status="FINISHED")
            if client.get_run(rid).info.status != "FINISHED":
                raise ValueError("tracking run did not finish")
        except Exception:
            client.set_terminated(rid, status="FAILED")
            raise
        print(rid)


if __name__ == "__main__":
    main()
