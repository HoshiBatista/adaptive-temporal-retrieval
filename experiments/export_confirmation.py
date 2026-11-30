"""Verify repeated frozen confirmation output and log metadata aggregates locally."""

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
    files = (
        "plan.json",
        "frozen_models.json",
        "predictions.jsonl",
        "per_query.jsonl",
        "summary.json",
    )
    hashes = {name: sha256_file(args.run / name) for name in files}
    for name, digest in hashes.items():
        if sha256_file(args.replay / name) != digest:
            raise ValueError(f"confirmation replay differs for {name}")
    plan = json.loads((args.run / "plan.json").read_text())
    source = source_snapshot(Path.cwd())
    if plan["source_snapshot_sha256"] != source["source_snapshot_sha256"]:
        raise ValueError("current source differs from collection")
    selection = Path("artifacts/m4/confirmation_selection_v1/plan.json")
    if hashes["plan.json"] != sha256_file(selection):
        raise ValueError("confirmation plan differs from pre-outcome selection")
    public = {
        "summary": json.loads((args.run / "summary.json").read_text()),
        "byte_identical_files_sha256": hashes,
        "encoder_profile": json.loads((args.run / "encoder_profile.json").read_text()),
        "replay_encoder_profile": json.loads((args.replay / "encoder_profile.json").read_text()),
        "scope": "prospective remaining train groups, shared corpus, frozen train500 fit",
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
                "mlflow.runName": "M4_20_remaining_train_group_confirmation",
                "temporalproof.phase": "M4_20",
            },
        ).info.run_id
        try:
            summary = public["summary"]
            for name in ("fit_count", "confirmation_count", "primary_positive_interval"):
                client.log_param(rid, name, summary[name])
            for model, values in summary["metrics"].items():
                for metric, value in values.items():
                    client.log_metric(rid, model + "." + metric, value["model"])
            client.log_artifact(rid, str(args.output), artifact_path="analysis")
            client.set_terminated(rid, status="FINISHED")
        except Exception:
            client.set_terminated(rid, status="FAILED")
            raise
        print(rid)


if __name__ == "__main__":
    main()
