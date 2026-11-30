"""Verify repeated M4.24 training diagnostics and log aggregates locally."""

import argparse
import json
from pathlib import Path

from temporalproof.data.source import sha256_file
from temporalproof.evaluation.baseline import source_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mlflow", action="store_true")
    args = parser.parse_args()
    files = ("plan.json", "per_group.jsonl", "summary.json")
    hashes = {name: sha256_file(args.run / name) for name in files}
    for name, digest in hashes.items():
        if sha256_file(args.replay / name) != digest:
            raise ValueError(f"robustness replay differs: {name}")
    summary = json.loads((args.run / "summary.json").read_text())
    if (
        summary["plan"]["source_snapshot_sha256"]
        != source_snapshot(Path.cwd())["source_snapshot_sha256"]
    ):
        raise ValueError("source changed since collection")
    public = {
        "summary": summary,
        "byte_identical_files_sha256": hashes,
        "scope": "retrospective train diagnostics; separate OOF and frozen cohorts",
        "random_control": (
            "uniform query selection without replacement at exactly the observed call count; "
            "fixed cached outcomes, not a group-bootstrap interval or an inference feature"
        ),
        "influence": "outcome-based exclusions are diagnostic only; deployed gate unchanged",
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
                "mlflow.runName": "M4_24_train_fixed_gate_group_robustness",
                "temporalproof.phase": "M4_24",
            },
        ).info.run_id
        try:
            client.log_param(rid, "scope", public["scope"])
            for cohort, result in summary["cohorts"].items():
                client.log_metric(rid, cohort + ".routed_queries", result["routed"])
                metric = result["metrics"]["ndcg_at_10"]
                for name in ("query_weighted_delta", "equal_group_weighted_delta"):
                    client.log_metric(rid, cohort + "." + name, metric[name])
                for k, values in metric["remove_largest_positive_group_sums"].items():
                    client.log_metric(rid, cohort + ".remove_top_" + k, values["delta"])
            # Only this allowlisted aggregate leaves the local evaluation directory.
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
