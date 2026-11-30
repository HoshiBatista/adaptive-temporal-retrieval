"""Export repeated Iota feature coverage with reserved-domain provenance."""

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
    hashes = {
        name: sha256_file(args.run / name)
        for name in ("plan.json", "document_features.jsonl", "query_features.jsonl", "summary.json")
    }
    for name, digest in hashes.items():
        if sha256_file(args.replay / name) != digest:
            raise ValueError(f"English audit replay differs: {name}")
    summary = json.loads((args.run / "summary.json").read_text())
    if (
        summary["plan"]["source_snapshot_sha256"]
        != source_snapshot(Path.cwd())["source_snapshot_sha256"]
    ):
        raise ValueError("source changed since collection")
    public = {
        "summary": summary,
        "byte_identical_files_sha256": hashes,
        "interpretation": (
            "retrospective development cue coverage only; no target selection, "
            "document validity, routing, ranking or annotation accuracy claim"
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
                "mlflow.runName": "M4_28_english_time_cues_iota_development_audit",
                "temporalproof.phase": "M4_28",
                "temporalproof.dataset": "TEMPO_Iota",
            },
        ).info.run_id
        try:
            client.log_param(rid, "reserved_domain", summary["reserved_domain"]["name"])
            client.log_param(rid, "scope", public["interpretation"])
            for cohort in ("queries", "documents"):
                for metric, value in summary[cohort].items():
                    if isinstance(value, (int, float)):
                        client.log_metric(rid, cohort + "." + metric, value)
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
