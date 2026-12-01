"""Verify completed follow-up against queue hashes and the preregistered Git tree."""

import argparse
import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path

from temporalproof.data.source import sha256_file

ROOT = Path("artifacts/cuda_20261201")
PUBLIC = Path("experiments/results/cuda_followup_20261201")
NAMES = (
    "transfer",
    "router_analysis",
    "seed1730_r2b",
    "seed1730_r3",
    "seed1730_var_ce",
    "seed1731_r2b",
    "seed1731_r3",
    "seed1731_var_ce",
    "robustness_analysis",
    "request_latency",
    "latency_analysis",
)


def require_hash(path, expected):
    if sha256_file(path) != expected:
        raise ValueError(f"evidence changed: {path}")


def git_source_digest(commit):
    names = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", commit], text=True
    ).splitlines()
    names = sorted(p for p in names if p.startswith("src/temporalproof/") and p.endswith(".py"))
    names += ["pyproject.toml", "uv.lock"]
    hashes = {
        p: hashlib.sha256(subprocess.check_output(["git", "show", f"{commit}:{p}"])).hexdigest()
        for p in names
    }
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def verify(root=ROOT, public=PUBLIC):
    path = root / "followup_queue_v1/status.json"
    state = json.loads(path.read_text())
    if state["state"] != "finished" or tuple(j["name"] for j in state["jobs"]) != NAMES:
        raise ValueError("requires complete frozen queue, all eleven jobs")
    if git_source_digest(state["git_commit"]) != state["source_snapshot_sha256"]:
        raise ValueError("queue source differs from preregistered Git tree")
    require_hash(Path("docs/combined_cuda_protocol.md"), state["protocol_sha256"])
    for script, expected in state["script_hashes"].items():
        require_hash(Path(script), expected)
    manifest_path = Path("configs/experiments/cuda_20261201/combined_frozen_inputs.json")
    for filename, expected in json.loads(manifest_path.read_text()).items():
        require_hash(Path(filename), expected)
    summaries, hashes, checkpoints = {}, {}, {}
    for job in state["jobs"]:
        if job["state"] != "finished" or job["exit_code"] != 0:
            raise ValueError("unfinished or failed job")
        output = Path(job["output"])
        summary_path = output / "summary.json"
        require_hash(summary_path, job["summary_sha256"])
        s = json.loads(summary_path.read_text())
        summaries[job["name"]] = s
        hashes[job["name"]] = sha256_file(summary_path)
        if "config" in job:
            require_hash(Path(job["config"]), job["config_sha256"])
            recorded = s.get("config_file_sha256", s.get("config_sha256"))
            if (
                recorded != job["config_sha256"]
                or s["source_snapshot_sha256"] != state["source_snapshot_sha256"]
            ):
                raise ValueError("config/source drift")
        if job["name"].endswith(("_r2b", "_r3")):
            if (
                s["smoke"]
                or s["device_profile"]["device"] != "cuda"
                or s["test_partition_analyzed"]
            ):
                raise ValueError("not full train/validation CUDA evidence")
            for epoch in s["epochs"]:
                if epoch["epoch"] == 0:
                    continue  # unfitted base-model reference; no newly written checkpoint
                require_hash(
                    output / f"checkpoint_epoch{epoch['epoch']}/model.safetensors",
                    epoch["checkpoint_sha256"],
                )
            checkpoints[job["name"]] = next(
                e["checkpoint_sha256"] for e in s["epochs"] if e["epoch"] == s["selected_epoch"]
            )
    for seed in (1730, 1731):
        r2 = summaries[f"seed{seed}_r2b"]
        r3 = summaries[f"seed{seed}_r3"]
        var = summaries[f"seed{seed}_var_ce"]
        candidates = root / f"robustness/seed{seed}/r2b/candidates_e5_ft_hybrid.jsonl"
        require_hash(candidates, r3["first_stage"]["candidates_sha256"])
        require_hash(candidates, var["r2b_candidates_sha256"])
        if r3["first_stage"]["summary_sha256"] != hashes[f"seed{seed}_r2b"]:
            raise ValueError("R3 dependency mismatch")
        if var["r3_checkpoint_sha256"] != checkpoints[f"seed{seed}_r3"]:
            raise ValueError("VAR checkpoint dependency mismatch")
        if any(s["config"]["seed"] != seed for s in (r2, r3, var)) or var["config"]["alphas"] != [
            0.25
        ]:
            raise ValueError("seed or alpha drift")
    transfer = summaries["transfer"]
    if transfer["fitting_on_transfer_domains"] or transfer["company_test_partition_analyzed"]:
        raise ValueError("transfer fitting or new test inference")
    for domain, result in transfer["results"].items():
        local = json.loads((root / f"t1_combined_v1/{domain}_summary.json").read_text())
        if local != result or result["query_count"] != 3000 or result["corpus_passages"] != 30000:
            raise ValueError("domain completeness/parity mismatch")
    # Check every public aggregate matches its original run, not only its declared hash.
    checked = []
    known = {h: summaries[name] for name, h in hashes.items()}
    for name in ("var_ce_validation_v1", "r4_full_v1", "family_router_v1"):
        p = root / name / "summary.json"
        known[sha256_file(p)] = json.loads(p.read_text())
    for p in sorted(public.glob("*.json")):
        data = json.loads(p.read_text())
        if "summary_sha256" in data:
            if (
                data["summary_sha256"] not in known
                or data["summary"] != known[data["summary_sha256"]]
            ):
                raise ValueError(f"export mismatch: {p}")
            checked.append(p.name)
    return {
        "stage": "CUDA_FOLLOWUP_VERIFIED",
        "preregistered_commit": state["git_commit"],
        "queue_status_sha256": sha256_file(path),
        "source_snapshot_sha256": state["source_snapshot_sha256"],
        "started_utc": state["started_utc"],
        "finished_utc": state["finished_utc"],
        "wall_seconds": (
            datetime.fromisoformat(state["finished_utc"])
            - datetime.fromisoformat(state["started_utc"])
        ).total_seconds(),
        "jobs": len(state["jobs"]),
        "summary_sha256": hashes,
        "selected_checkpoint_sha256": checkpoints,
        "public_aggregates_checked": checked,
        "new_company_test_inference": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = verify()
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(
        json.dumps({k: result[k] for k in ("jobs", "wall_seconds", "new_company_test_inference")})
    )


if __name__ == "__main__":
    main()
