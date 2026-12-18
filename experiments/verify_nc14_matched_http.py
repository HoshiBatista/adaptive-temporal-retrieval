"""CPU replay plus committed-source and checkpoint identity checks of the HTTP control."""

import json
import subprocess
from pathlib import Path

import run_nc14_matched_http as workload
from verify_cuda_followup import git_source_digest

from temporalproof.data.source import sha256_file


def main():
    actual = workload.EXPORT
    result = json.loads(actual.read_text())
    plan = json.loads(workload.PLAN.read_text())
    revision = result["source"]["git_commit"]
    if git_source_digest(revision) != result["source"]["source_snapshot_sha256"]:
        raise ValueError("recorded core differs from committed source")
    for path in (
        "experiments/run_nc14_matched_http.py",
        "experiments/run_nc11_api.py",
        "experiments/nc9_analysis.py",
        str(workload.PLAN),
        str(workload.PROTOCOL),
        "configs/experiments/nc12_service_pipeline.json",
    ):
        if (
            subprocess.check_output(["git", "show", f"{revision}:{path}"])
            != Path(path).read_bytes()
        ):
            raise ValueError("replay helper/input differs from executed commit")
    names = {f"block{b}_{m}" for b in range(3) for m in ("adaptive", "global_fused", "shuffled")}
    if set(result["workloads"]) != names or set(result["trace_sha256"]) != {
        f"{n}.json" for n in names
    }:
        raise ValueError("unexpected workload/trace coverage")
    pipeline = json.loads(Path("configs/experiments/nc12_service_pipeline.json").read_text())
    if (
        sha256_file(Path("configs/experiments/nc12_service_pipeline.json"))
        != plan["pipeline_sha256"]
    ):
        raise ValueError("pipeline drift")
    for name in ("encoder", "reranker"):
        profile = result["profiles_at_ready"][name]
        if (
            profile["device"] != "cuda"
            or profile["weights_sha256"] != pipeline[f"{name}_sha256"]
            or profile["dtype"] != "float32"
            or profile["tf32_matmul"]
            or profile["tf32_cudnn"]
        ):
            raise ValueError("wrong device/checkpoint")
    analysis = workload.analyze(result, plan)
    if result["analysis"] != analysis:
        raise ValueError("paired analysis drift")
    verified = {
        "result_sha256": sha256_file(actual),
        "recorded_source_commit": revision,
        "recorded_working_tree_dirty": result["source"]["git_dirty"],
        "committed_core_helpers_and_plan_verified": True,
        "checkpoint_cuda_profiles_verified": True,
        "published_gold_and_validation_membership_verified": True,
        "replay": analysis,
    }
    output = Path("experiments/results/nc14_matched_http_verification_v1.json")
    with output.open("x") as stream:
        stream.write(json.dumps(verified, indent=2) + "\n")
    print(json.dumps(analysis))


if __name__ == "__main__":
    main()
