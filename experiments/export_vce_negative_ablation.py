"""Verify matched VCE ablation artifacts and export aggregate-only evidence."""

import argparse
import json
from pathlib import Path

from temporalproof.data.source import sha256_file
from temporalproof.evaluation.baseline import source_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mlflow", action="store_true")
    args = parser.parse_args()
    summary = json.loads((args.run / "summary.json").read_text())
    if (
        summary["plan"]["source_snapshot_sha256"]
        != source_snapshot(Path.cwd())["source_snapshot_sha256"]
    ):
        raise ValueError("source changed since ablation")
    hashes = {name: sha256_file(args.run / name) for name in ("plan.json", "summary.json")}
    common_ids = None
    for policy, training in summary["training"].items():
        root = args.run / policy
        if sha256_file(root / "checkpoint/model.safetensors") != training["checkpoint_sha256"]:
            raise ValueError("trained checkpoint changed")
        if training["groups"] != summary["plan"]["groups_per_arm"]:
            raise ValueError("positive support differs between arms")
        if (
            training["real_negatives_used"] + training["synthetic_negatives_used"]
            != 3 * training["groups"]
        ):
            raise ValueError("negative budget differs")
        rows = [json.loads(line) for line in (root / "per_query.jsonl").read_text().splitlines()]
        ids = [row["query_id"] for row in rows]
        if ids != summary["plan"]["selected_dev_ids"]:
            raise ValueError("evaluation IDs differ from frozen development set")
        if common_ids is not None and common_ids != ids:
            raise ValueError("arm evaluation order differs")
        common_ids = ids
        for name in ("predictions.jsonl", "per_query.jsonl", "training.json"):
            hashes[policy + "/" + name] = sha256_file(root / name)
    result = {
        "summary": summary,
        "evidence_sha256": hashes,
        "interpretation": (
            "matched-support train-development study; synthetic negatives are weak labels; "
            "no held-out claim"
        ),
    }
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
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
                "mlflow.runName": "VCE_A1_matched_negative_policy_cuda",
                "temporalproof.phase": "VCE_A1",
            },
        ).info.run_id
        try:
            client.log_param(rid, "config_sha256", summary["plan"]["config_sha256"])
            client.log_param(rid, "groups_per_arm", summary["plan"]["groups_per_arm"])
            for policy, means in summary["means"].items():
                for metric, value in means.items():
                    client.log_metric(rid, policy + "." + metric, value)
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
