"""Export hash-verified M4.23 development aggregates to local tracking."""

import argparse
import json
import platform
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
    names = ("plan.json", "predictions.jsonl", "per_query.jsonl", "summary.json")
    hashes = {name: sha256_file(args.run / name) for name in names}
    for name, digest in hashes.items():
        if sha256_file(args.replay / name) != digest:
            raise ValueError(f"replay differs: {name}")
    summary = json.loads((args.run / "summary.json").read_text())
    if (
        summary["plan"]["source_snapshot_sha256"]
        != source_snapshot(Path.cwd())["source_snapshot_sha256"]
    ):
        raise ValueError("source changed after collection")
    public = {
        "summary": summary,
        "byte_identical_files_sha256": hashes,
        "timing": json.loads((args.run / "timing.json").read_text()),
        "replay_timing": json.loads((args.replay / "timing.json").read_text()),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "threads": {name: 1 for name in ("OMP", "MKL", "OPENBLAS")},
        },
        "interpretation": (
            "validation-motivated development result; intervals are not selection-adjusted"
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
                "mlflow.runName": "M4_23_fixed_date_gate_development_validation",
                "temporalproof.phase": "M4_23",
            },
        ).info.run_id
        try:
            client.log_param(rid, "provenance", summary["plan"]["provenance"])
            client.log_metric(rid, "route_fraction", summary["route_fraction"])
            for comparison, metrics in summary["metrics"].items():
                for metric, values in metrics.items():
                    client.log_metric(rid, comparison + "." + metric, values["delta"])
            for method, values in public["timing"]["methods"].items():
                client.log_metric(rid, method + ".mean_ms", values["mean_ms"])
            # Deliberate allowlist: aggregate only, never raw text or per-query evidence.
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
