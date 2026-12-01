"""Preregistered CUDA follow-up queue: transfer, routing, procedure seeds, idle latency."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from temporalproof.data.source import sha256_file
from temporalproof.evaluation.baseline import source_snapshot

ROOT = Path("artifacts/cuda_20261201")
CONFIGS = Path("configs/experiments/cuda_20261201")


def jobs():
    out = []

    def add(name, module, config, output, extra=()):
        path = CONFIGS / (config + ".json")
        out.append(
            {
                "name": name,
                "output": str(output),
                "state": "pending",
                "command": [
                    sys.executable,
                    "-m",
                    "temporalproof.evaluation." + module,
                    "--config",
                    str(path),
                    "--output-dir",
                    str(output),
                    *extra,
                ],
                "config": str(path),
                "config_sha256": sha256_file(path),
            }
        )

    def report(phase, output):
        out.append(
            {
                "name": phase + "_analysis",
                "output": str(output),
                "state": "pending",
                "command": [
                    sys.executable,
                    "experiments/summarize_cuda_followup.py",
                    "--phase",
                    phase,
                    "--output-dir",
                    str(output),
                ],
            }
        )

    add("transfer", "transfer_t1", "t1_combined", ROOT / "t1_combined_v1")
    report("router", ROOT / "family_router_analysis_v1")
    for seed in (1730, 1731):
        root = ROOT / "robustness" / f"seed{seed}"
        add(f"seed{seed}_r2b", "dense_finetune", f"seed{seed}_r2b", root / "r2b")
        add(
            f"seed{seed}_r3",
            "rerank_finetune",
            f"seed{seed}_r3",
            root / "r3",
            ["--r2b-dir", str(root / "r2b")],
        )
        add(
            f"seed{seed}_var_ce",
            "var_ce",
            f"seed{seed}_var_ce",
            root / "var_ce",
            ["--partition", "validation"],
        )
    report("robustness", ROOT / "robustness_analysis_v1")
    add("request_latency", "online_latency", "t1_combined", ROOT / "request_latency_v1")
    report("latency", ROOT / "request_latency_analysis_v1")
    return out


def now():
    return datetime.now(UTC).isoformat()


def write_state(path, state):
    state["updated_utc"] = now()
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue-dir", type=Path, default=ROOT / "followup_queue_v1")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    # Both protocol and exact experiment source/configuration must already be public in git.
    if not args.plan_only:
        subprocess.run(["git", "fetch", "origin", "main"], check=True, stdout=subprocess.DEVNULL)
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        remote = subprocess.check_output(["git", "rev-parse", "origin/main"], text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        if head != remote or dirty:
            raise ValueError(
                "preregistration requires clean, pushed HEAD before held-out inference"
            )
    frozen = json.loads((CONFIGS / "combined_frozen_inputs.json").read_text())
    for input_path, expected in frozen.items():
        if sha256_file(Path(input_path)) != expected:
            raise ValueError("preregistered frozen input changed: " + input_path)
    planned = jobs()
    for job in planned:
        if Path(job["output"]).exists():
            raise ValueError("planned output already exists: " + job["output"])
    state = {
        "state": "planned",
        "queue_pid": os.getpid(),
        "started_utc": now(),
        "source_snapshot_sha256": source_snapshot(Path.cwd())["source_snapshot_sha256"],
        "runner_sha256": sha256_file(Path(__file__)),
        "script_hashes": {
            str(p): sha256_file(p)
            for p in (Path(__file__), Path("experiments/summarize_cuda_followup.py"))
        },
        "protocol_sha256": sha256_file(Path("docs/combined_cuda_protocol.md")),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "jobs": planned,
        "parallel_gpu_jobs": 1,
        "paused_jobs_excluded": ["F1 new test447", "E1 Rust CPU benchmark"],
        "provenance": (
            "CUDA reconstruction; original Mac checkpoints unavailable; no weight-identity claim"
        ),
    }
    args.queue_dir.mkdir(parents=True, exist_ok=False)
    path = args.queue_dir / "status.json"
    write_state(path, state)
    if args.plan_only:
        print(path)
        return
    env = os.environ.copy()
    env.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONUNBUFFERED="1",
        CUDA_VISIBLE_DEVICES="0",
    )
    state["state"] = "running"
    child = None

    def stop(signum, frame):
        if child is not None and child.poll() is None:
            child.terminate()
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        for job in planned:
            for script, expected in state["script_hashes"].items():
                if sha256_file(Path(script)) != expected:
                    raise ValueError("queued script changed: " + script)
            if sha256_file(Path("docs/combined_cuda_protocol.md")) != state["protocol_sha256"]:
                raise ValueError("preregistered protocol changed")
            if (
                source_snapshot(Path.cwd())["source_snapshot_sha256"]
                != state["source_snapshot_sha256"]
            ):
                raise ValueError("source changed; refusing to mix experimental code between jobs")
            if "config" in job and sha256_file(Path(job["config"])) != job["config_sha256"]:
                raise ValueError("queued config changed")
            job.update(state="running", started_utc=now())
            state["current_job"] = job["name"]
            log_path = args.queue_dir / (job["name"] + ".log")
            job["log"] = str(log_path)
            with log_path.open("x") as log:
                child = subprocess.Popen(
                    job["command"], stdout=log, stderr=subprocess.STDOUT, env=env
                )
                job["pid"] = child.pid
                write_state(path, state)
                print(f"Started {job['name']} pid={child.pid}", flush=True)
                while child.poll() is None:
                    time.sleep(10)
                    write_state(path, state)
            job.update(exit_code=child.returncode, finished_utc=now())
            if child.returncode != 0:
                job["state"] = "failed"
                raise RuntimeError(f"{job['name']} failed; see {log_path}")
            summary_path = Path(job["output"])
            if summary_path.is_dir():
                summary_path /= "summary.json"
            summary = json.loads(summary_path.read_text())
            if job["name"].endswith(("_r2b", "_r3")):
                if summary.get("smoke") or summary["device_profile"]["device"] != "cuda":
                    raise ValueError("expected a completed non-smoke CUDA training run")
            job.update(state="finished", summary_sha256=sha256_file(summary_path))
            job["selected_epoch"] = summary.get("selected_epoch")
            job["checkpoint_sha256"] = summary.get(
                "selected_checkpoint_sha256", summary.get("checkpoint_sha256")
            )
            write_state(path, state)
            print(f"Finished {job['name']}", flush=True)
        state["state"] = "finished"
    except BaseException as exc:
        state.update(
            state="stopped" if isinstance(exc, KeyboardInterrupt) else "failed",
            error=f"{type(exc).__name__}: {exc}",
        )
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait()
        if "current_job" in state:
            current = next(j for j in planned if j["name"] == state["current_job"])
            if current["state"] == "running":
                current.update(state="failed", finished_utc=now())
        write_state(path, state)
        raise
    finally:
        state["finished_utc"] = now()
        write_state(path, state)


if __name__ == "__main__":
    main()
