"""Durable train-only nested router queue, one CUDA training process at a time."""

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
from temporalproof.training.nested_plan import NestedConfig, load_plan

ROOT = Path("artifacts/router_nested_cuda_v1")
CONFIG = Path("configs/experiments/router_nested_cuda_v1.json")


def jobs():
    out = []
    for name, module, extra in [
        ("prepare", "nested_fold", ["--job", "prepare"]),
        *[(f"inner{i}", "nested_fold", ["--job", f"inner{i}"]) for i in range(4)],
        ("router_fit", "nested_router", ["--phase", "fit"]),
        ("outer", "nested_fold", ["--job", "outer"]),
        ("evaluation", "nested_router", ["--phase", "evaluate"]),
    ]:
        out.append(
            {
                "name": name,
                "output": str(ROOT / name),
                "state": "pending",
                "command": [
                    sys.executable,
                    "-m",
                    "temporalproof.evaluation." + module,
                    "--config",
                    str(CONFIG),
                    "--output-dir",
                    str(ROOT / name),
                    *extra,
                ],
                "config": str(CONFIG),
                "config_sha256": sha256_file(CONFIG),
            }
        )
    out.append(
        {
            "name": "export",
            "output": str(ROOT / "export"),
            "state": "pending",
            "command": [
                sys.executable,
                "experiments/export_nested_router.py",
                "--config",
                str(CONFIG),
                "--output-dir",
                str(ROOT / "export"),
            ],
            "config": str(CONFIG),
            "config_sha256": sha256_file(CONFIG),
        }
    )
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
    parser.add_argument("--queue-dir", type=Path, default=ROOT / "queue")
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
    config = NestedConfig.model_validate_json(CONFIG.read_text())
    load_plan(config)
    if Path(config.root) != ROOT:
        raise ValueError("queue/config root mismatch")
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
            for p in (Path(__file__), Path("experiments/export_nested_router.py"))
        },
        "protocol_sha256": sha256_file(Path("docs/router_nested_protocol.md")),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "jobs": planned,
        "parallel_gpu_jobs": 1,
        "paused_jobs_excluded": ["validation495", "new test447", "transfer reruns", "E1"],
        "provenance": (
            "Train-only inner cross-fitting; outer procedural holdout; historical exposure"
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
            load_plan(config)
            for script, expected in state["script_hashes"].items():
                if sha256_file(Path(script)) != expected:
                    raise ValueError("queued script changed: " + script)
            if sha256_file(Path("docs/router_nested_protocol.md")) != state["protocol_sha256"]:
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
            if job["name"].startswith("inner") or job["name"] == "outer":
                if (
                    summary["device_profile"]["device"] != "cuda"
                    or summary["new_validation_transfer_test_inference"]
                ):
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
