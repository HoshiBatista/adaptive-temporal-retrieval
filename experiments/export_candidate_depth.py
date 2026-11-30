"""Verify independent train500 replay and export aggregate evidence."""

import argparse
import json
from pathlib import Path

from temporalproof.data.source import sha256_file
from temporalproof.evaluation.baseline import source_snapshot
from temporalproof.evaluation.pilot import read_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mlflow", action="store_true")
    args = parser.parse_args()
    stable = ["plan.json", "per_query.jsonl", "expanded_ranks.jsonl", "summary.json"]
    hashes = {name: sha256_file(args.run / name) for name in stable}
    for name, digest in hashes.items():
        if sha256_file(args.replay / name) != digest:
            raise ValueError(f"replay differs for {name}")
    summary = json.loads((args.run / "summary.json").read_text())
    if summary["rankings_sha256"] != hashes["expanded_ranks.jsonl"]:
        raise ValueError("rankings checksum differs from summary")
    if summary["source_snapshot_sha256"] != source_snapshot(Path.cwd())["source_snapshot_sha256"]:
        raise ValueError("current source differs from the experiment")
    rows = read_rows(args.run / "per_query.jsonl")
    zero = [row for row in rows if row["coverage"]["baseline_zero"]]
    if len(rows) != summary["query_count"] or len(zero) != summary["coverage"]["baseline_zero"]:
        raise ValueError("coverage rows differ from summary")
    public = {
        "summary": summary,
        "byte_identical_files_sha256": hashes,
        "timing": json.loads((args.run / "timing.json").read_text()),
        "replay_timing": json.loads((args.replay / "timing.json").read_text()),
        "baseline_zero_slice": {
            "query_count": len(zero),
            "expanded_mean_recall_at_100": (
                sum(row["expanded"]["recall_at_100"] for row in zero) / len(zero) if zero else None
            ),
            "queries_with_expanded_top10_positive": sum(
                row["expanded"]["recall_at_10"] > 0 for row in zero
            ),
        },
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(public, stream, indent=2, sort_keys=True)
        stream.write("\n")
    if args.mlflow:
        log_summary(args.output, summary)


def log_summary(path, summary):
    from temporalproof.tracking.local import DEFAULT_STORE, EXPERIMENT, local_client

    client = local_client()
    experiment = client.get_experiment_by_name(EXPERIMENT)
    uri = (DEFAULT_STORE / "artifacts" / EXPERIMENT).resolve().as_uri()
    if experiment is None or experiment.artifact_location != uri:
        raise ValueError("existing local experiment store required")
    run = client.create_run(
        experiment.experiment_id,
        tags={
            "mlflow.runName": summary.get("experiment", "M4.8") + "_candidate_train500",
            "temporalproof.phase": summary.get("experiment", "M4.8"),
        },
    )
    rid = run.info.run_id
    try:
        for name in ("partition", "baseline_depth", "expanded_depth", "train_gate_passed"):
            client.log_param(rid, name, summary[name])
        for name, metrics in summary["metrics"].items():
            for field in ("baseline", "expanded", "delta"):
                client.log_metric(rid, f"{name}.{field}", metrics[field])
        for name, count in summary["coverage"].items():
            client.log_metric(rid, f"coverage.{name}", count)
        client.log_artifact(rid, str(path), artifact_path="analysis")
        client.set_terminated(rid, status="FINISHED")
    except Exception:
        client.set_terminated(rid, status="FAILED")
        raise
    print(rid)


if __name__ == "__main__":
    main()
