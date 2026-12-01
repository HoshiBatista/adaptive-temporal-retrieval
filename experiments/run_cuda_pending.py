"""Sequential research queue with durable status; does not run T1/final test."""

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
ABLATIONS = (
    "a0_control",
    "a1_no_siblings",
    "a2_no_lexical",
    "a3_in_batch_only",
    "a4_no_alias_protection",
)


def jobs():
    out = []
    for name, module, config, output, extra in (
        ("r2b_full", "dense_finetune", "r2b_e5_finetune", ROOT / "r2b_full_v1", []),
        (
            "r3_full",
            "rerank_finetune",
            "r3_cross_encoder",
            ROOT / "r3_full_v1",
            ["--r2b-dir", str(ROOT / "r2b_full_v1")],
        ),
        ("version_ce", "version_ce", "version_ce_v1", ROOT / "vce_full_v1", []),
        *(
            (name, "dense_finetune", "r2b_ablation_" + name, ROOT / "r2b_ablation" / name, [])
            for name in ABLATIONS
        ),
    ):
        config_path = CONFIGS / (config + ".json")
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
                    str(config_path),
                    "--output-dir",
                    str(output),
                    *extra,
                ],
                "config": str(config_path),
                "config_sha256": sha256_file(config_path),
            }
        )
    out.append(
        {
            "name": "ablation_comparison",
            "output": str(ROOT / "r2b_ablation/comparison_v1.json"),
            "state": "pending",
            "command": [
                sys.executable,
                "-m",
                "temporalproof.evaluation.r2b_ablation",
                "--runs",
                str(ROOT / "r2b_ablation"),
                "--output",
                str(ROOT / "r2b_ablation/comparison_v1.json"),
            ],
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
    parser.add_argument("--queue-dir", type=Path, default=ROOT / "queue_v1")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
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
        "jobs": planned,
        "parallel_gpu_jobs": 1,
        "paused_jobs_excluded": ["T1", "F1", "E1 CPU benchmark"],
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
            if job["name"] != "ablation_comparison":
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
