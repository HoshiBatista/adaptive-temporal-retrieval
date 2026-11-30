"""Verify repeated TEMPO smoke and log metadata-only results locally."""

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
        for name in ("plan.json", "predictions.jsonl", "per_query.jsonl", "summary.json")
    }
    for name, digest in hashes.items():
        if sha256_file(args.replay / name) != digest:
            raise ValueError(f"TEMPO replay differs: {name}")
    summary = json.loads((args.run / "summary.json").read_text())
    if (
        summary["plan"]["source_snapshot_sha256"]
        != source_snapshot(Path.cwd())["source_snapshot_sha256"]
    ):
        raise ValueError("source changed since collection")
    sources = Path("experiments/configs/m4_tempo_iota_sources_v1.json")
    public = {
        "summary": summary,
        "byte_identical_files_sha256": hashes,
        "sources_manifest_sha256": sha256_file(sources),
        "sources": json.loads(sources.read_text()),
        "resources": json.loads((args.run / "resources.json").read_text()),
        "replay_resources": json.loads((args.replay / "resources.json").read_text()),
        "interpretation": (
            "10-query technical transfer smoke, zero frozen-gate coverage; "
            "local BM25 differs from official Lucene and primary retains hard negatives"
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
                "mlflow.runName": "M4_27_tempo_iota_zero_shot_transfer",
                "temporalproof.phase": "M4_27",
                "temporalproof.dataset": "TEMPO_Iota",
            },
        ).info.run_id
        try:
            client.log_param(rid, "dataset_revision", summary["plan"]["dataset_revision"])
            client.log_param(rid, "scope", public["interpretation"])
            client.log_metric(rid, "routed_queries", summary["routed_queries"])
            for mode, metrics in summary["method_means"].items():
                for metric, value in metrics.items():
                    client.log_metric(rid, mode + "." + metric, value)
            # This aggregate is the only uploaded artifact; text/ranks remain local.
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
