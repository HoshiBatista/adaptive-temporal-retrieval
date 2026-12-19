"""Read-only replay of measured historical routing costs; no new timing claims."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import run_nc13_api
import run_nc14_matched_http as matched
from verify_cuda_followup import git_source_digest

from temporalproof.data.source import sha256_file

EXPORT = Path("experiments/results/nc18_router_cost_replay_v1.json")


def replay():
    data = json.loads(matched.EXPORT.read_text())
    plan = json.loads(matched.PLAN.read_text())
    old_verification = Path("experiments/results/nc14_matched_http_verification_v1.json")
    recorded = json.loads(old_verification.read_text())
    if sha256_file(matched.EXPORT) != recorded["result_sha256"]:
        raise ValueError("historical HTTP aggregate drift")
    revision = data["source"]["git_commit"]
    if git_source_digest(revision) != data["source"]["source_snapshot_sha256"]:
        raise ValueError("recorded source drift")
    for path in (
        "experiments/run_nc14_matched_http.py",
        "experiments/run_nc11_api.py",
        "experiments/nc9_analysis.py",
        str(matched.PLAN),
        str(matched.PROTOCOL),
        "configs/experiments/nc12_service_pipeline.json",
    ):
        if (
            subprocess.check_output(["git", "show", f"{revision}:{path}"])
            != Path(path).read_bytes()
        ):
            raise ValueError("recorded helper/config drift")
    analysis = matched.analyze(data, plan)
    if analysis != data["analysis"] or analysis != recorded["replay"]:
        raise ValueError("historical source/gold/rank replay differs")
    seconds = {
        name: float(
            np.mean([data["workloads"][f"block{b}_{name}"]["wall_seconds"] for b in range(3)])
        )
        for name in ("adaptive", "global_fused", "shuffled")
    }
    bench = run_nc13_api.configure()
    original = json.loads(bench.EXPORT.read_text())
    verified = bench.verify_saved(original)
    return {
        "scope": "read-only CPU replay of completed NC13/14 HTTP measurements",
        "nc14_requests_reverified": analysis["requests_verified"],
        "nc13_requests_reverified": verified["requests_verified"],
        "nc14_quality_queries": analysis["unique_quality_queries"],
        "nc14_mean_100_request_wall_seconds": seconds,
        "nc14_observed_adaptive_wall_reduction_fraction_vs_global": 1
        - seconds["adaptive"] / seconds["global_fused"],
        "nc14_actual_ce_pairs_per_block": {
            name: data["workloads"][f"block0_{name}"]["ce_pairs"] for name in seconds
        },
        "new_policy_latency_measured": False,
        "new_gpu_workload": False,
        "request_peak_vram_measured": False,
        "ni_established": False,
        "input_sha256": {
            str(p): sha256_file(p)
            for p in (matched.EXPORT, matched.PLAN, old_verification, bench.EXPORT)
        },
        "script_sha256": sha256_file(Path(__file__)),
        "warning": (
            "Observed warm-loopback reused-validation cost; "
            "no new-policy latency, ms-matched superiority, NI or production SLO."
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = replay()
    if args.verify:
        if result != json.loads(EXPORT.read_text()):
            raise ValueError("cost replay differs")
        print("NC18 historical HTTP cost/source/gold replay passed")
    else:
        with EXPORT.open("x") as stream:
            stream.write(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result))
