"""Verify completed CUDA queue evidence and export only aggregate summaries."""

import argparse
import json
from datetime import datetime
from pathlib import Path

from temporalproof.data.source import sha256_file

JOBS = (
    "r2b_full",
    "r3_full",
    "version_ce",
    "a0_control",
    "a1_no_siblings",
    "a2_no_lexical",
    "a3_in_batch_only",
    "a4_no_alias_protection",
    "ablation_comparison",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/cuda_20261201"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("experiments/results/cuda_20261201")
    )
    args = parser.parse_args()
    status_path = args.root / "queue_v1/status.json"
    status = json.loads(status_path.read_text())
    if status["state"] != "finished" or tuple(j["name"] for j in status["jobs"]) != JOBS:
        raise ValueError("requires the complete frozen CUDA queue")
    summaries, hashes, checkpoints = {}, {}, {}
    for job in status["jobs"]:
        if job["state"] != "finished" or job["exit_code"] != 0:
            raise ValueError("job did not finish successfully")
        output = Path(job["output"])
        path = output / "summary.json" if output.is_dir() else output
        hashes[job["name"]] = sha256_file(path)
        if hashes[job["name"]] != job["summary_sha256"]:
            raise ValueError("summary differs from queue completion evidence")
        summary = json.loads(path.read_text())
        if job["name"] != "ablation_comparison":
            if summary.get("smoke") or summary["device_profile"]["device"] != "cuda":
                raise ValueError("expected a full CUDA job")
            if summary["source_snapshot_sha256"] != status["source_snapshot_sha256"]:
                raise ValueError("jobs did not use the same source snapshot")
            if sha256_file(Path(job["config"])) != job["config_sha256"]:
                raise ValueError("job configuration changed")
            if summary["config_file_sha256"] != job["config_sha256"]:
                raise ValueError("summary config differs from actual queued config")
            for epoch in summary.get("epochs", []):
                if epoch.get("checkpoint_sha256"):
                    weight = output / f"checkpoint_epoch{epoch['epoch']}" / "model.safetensors"
                    if sha256_file(weight) != epoch["checkpoint_sha256"]:
                        raise ValueError("epoch checkpoint mismatch")
            if "selected_epoch" in summary:
                chosen = next(
                    e for e in summary["epochs"] if e["epoch"] == summary["selected_epoch"]
                )
                checkpoints[job["name"]] = chosen["checkpoint_sha256"]
            else:
                checkpoints[job["name"]] = summary["checkpoint_sha256"]
                if (
                    sha256_file(output / "checkpoint/model.safetensors")
                    != summary["checkpoint_sha256"]
                ):
                    raise ValueError("VCE checkpoint mismatch")
        summaries[job["name"]] = summary
    if summaries["r3_full"]["first_stage"]["summary_sha256"] != hashes["r2b_full"]:
        raise ValueError("R3 depends on a different R2b summary")
    if summaries["r3_full"]["first_stage"]["candidates_sha256"] != sha256_file(
        Path(status["jobs"][0]["output"]) / "candidates_e5_ft_hybrid.jsonl"
    ):
        raise ValueError("R3 candidate dependency mismatch")
    if summaries["version_ce"]["start_checkpoint_sha256"] != checkpoints["r3_full"]:
        raise ValueError("VCE did not start from the selected R3 state")
    if summaries["version_ce"]["validation_or_test_used"]:
        raise ValueError("VCE must be internal-development-only")
    first_epoch = next(e for e in summaries["r2b_full"]["epochs"] if e["epoch"] == 1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "stage": "CUDA_QUEUE_20261201",
        "queue_status_sha256": sha256_file(status_path),
        "source_snapshot_sha256": status["source_snapshot_sha256"],
        "started_utc": status["started_utc"],
        "finished_utc": status["finished_utc"],
        "wall_seconds": (
            datetime.fromisoformat(status["finished_utc"])
            - datetime.fromisoformat(status["started_utc"])
        ).total_seconds(),
        "summary_sha256": hashes,
        "selected_checkpoints_sha256": checkpoints,
        "a0_matches_full_r2b_epoch1_weights": first_epoch["checkpoint_sha256"]
        == checkpoints["a0_control"],
        "t1_or_f1_executed": False,
        "provenance": status["provenance"],
    }
    for name in JOBS:
        job = next(j for j in status["jobs"] if j["name"] == name)
        record = {
            "summary": summaries[name],
            "source_summary_sha256": hashes[name],
            "selected_checkpoint_sha256": checkpoints.get(name),
            "started_utc": job["started_utc"],
            "finished_utc": job["finished_utc"],
            "provenance": status["provenance"],
            "scope_clarification": (
                "Actual hardware is CUDA per device_profile. Legacy mps_cache_release/"
                "MPS latency text labels in raw summaries are historical naming; "
                "no raw summary is rewritten. This export contains no weights or per-query text."
            ),
        }
        with (args.output_dir / (name + ".json")).open("x") as stream:
            json.dump(record, stream, indent=2, sort_keys=True)
            stream.write("\n")
    with (args.output_dir / "manifest.json").open("x") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
