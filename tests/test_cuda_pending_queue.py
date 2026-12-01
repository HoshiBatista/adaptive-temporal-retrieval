import importlib.util
import json
import sys
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("cuda_queue", "experiments/run_cuda_pending.py")
queue = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(queue)


def test_frozen_gpu_configs_only_change_device_and_checkpoint_paths():
    for job in queue.jobs():
        if "config" not in job:
            continue
        path = Path(job["config"])
        gpu = json.loads(path.read_text())
        mac = json.loads((Path("configs/experiments") / path.name).read_text())
        assert gpu["device"] == "cuda"
        changed = {key for key in gpu if gpu[key] != mac[key]}
        allowed = (
            {"device", "r2b_run", "r3_run"} if path.name == "version_ce_v1.json" else {"device"}
        )
        assert changed <= allowed


def test_queue_orders_dependencies_and_excludes_paused_heldout_runs():
    jobs = queue.jobs()
    assert [job["name"] for job in jobs[:3]] == ["r2b_full", "r3_full", "version_ce"]
    assert len({job["output"] for job in jobs}) == len(jobs) == 9
    assert jobs[-1]["name"] == "ablation_comparison"
    assert all(
        "transfer_t1" not in " ".join(j["command"]) and "final_test" not in " ".join(j["command"])
        for j in jobs
    )


def test_failed_job_stops_queue_and_preserves_pending_dependencies(tmp_path, monkeypatch):
    jobs = [
        {
            "name": "failure",
            "state": "pending",
            "output": str(tmp_path / "not_written"),
            "command": [sys.executable, "-c", "raise SystemExit(7)"],
        },
        {
            "name": "later",
            "state": "pending",
            "output": str(tmp_path / "also_not_written"),
            "command": [sys.executable, "-c", "raise SystemExit(0)"],
        },
    ]
    monkeypatch.setattr(queue, "jobs", lambda: jobs)
    monkeypatch.setattr(queue, "source_snapshot", lambda _: {"source_snapshot_sha256": "a" * 64})
    original_sleep = queue.time.sleep
    monkeypatch.setattr(queue.time, "sleep", lambda _: original_sleep(0.01))
    root = tmp_path / "queue"
    monkeypatch.setattr(sys, "argv", ["queue", "--queue-dir", str(root)])
    with pytest.raises(RuntimeError, match="failure failed"):
        queue.main()
    state = json.loads((root / "status.json").read_text())
    assert state["state"] == "failed"
    assert state["jobs"][0]["exit_code"] == 7
    assert state["jobs"][1]["state"] == "pending"
    assert not (root / "later.log").exists()
