"""Verify terminal external work, independently diagnose long queries, publish evidence."""

import hashlib
import json
import os
import signal
import subprocess
import time
from pathlib import Path

import run_nc11_completion as control

from temporalproof.data.source import sha256_file
from temporalproof.evaluation.baseline import source_snapshot

ROOT = Path("artifacts/nc13_safe_completion_v1")
PINNED = (
    "experiments/run_nc13_completion.py",
    "experiments/verify_nc13_external.py",
    "experiments/run_nc13_truncation.py",
    "experiments/report_nc13_completion.py",
    "experiments/finalize_nc9_after_runs.py",
    "experiments/run_nc11_completion.py",
    "experiments/run_nc13_safe_external.py",
    "experiments/run_nc13_external.py",
    "experiments/run_nc10_external.py",
    "experiments/run_nc9_external.py",
    "experiments/nc9_external_support.py",
    "experiments/nc9_analysis.py",
    "configs/experiments/nc13_long_query_v1.json",
    "configs/experiments/nc9_external_v1.json",
    "docs/nc13_protocol.md",
    "docs/nc13_safe_continuation_protocol.md",
    "docs/nc13_completion_protocol.md",
    "experiments/results/nc13_api_v1.json",
    "experiments/results/nc13_api_verification_v1.json",
)
PUBLICATIONS = {
    "experiments/results/nc13r_external_hsm_v1.json",
    "experiments/results/nc13r_external_politics_v1.json",
    "experiments/results/nc13r_external_v1.json",
    "experiments/results/nc13r_external_verification_v1.json",
    "experiments/results/nc13_long_query_v1.json",
    "docs/nc13_completed_report.md",
    "docs/agent/CURRENT_STATUS.md",
    "docs/thesis/evidence_matrix.md",
    "docs/thesis/07_results.md",
}


def main():
    signal.signal(signal.SIGTERM, control.stop)
    signal.signal(signal.SIGINT, control.stop)
    source = source_snapshot(Path.cwd())
    if source["git_dirty"]:
        raise ValueError("commit completion implementation before launch")
    ROOT.mkdir(exist_ok=False)
    control.ROOT = ROOT
    control.EXTERNAL = Path("artifacts/nc13_external_safe_v1/status.json")
    control.PUBLICATIONS = PUBLICATIONS
    pinned = {p: sha256_file(Path(p)) for p in PINNED}
    remote = hashlib.sha256(control.git("remote", "get-url", "--push", "origin").encode())
    (ROOT / "frozen_inputs.json").write_text(json.dumps({"source": source, "hashes": pinned}))
    (ROOT / "pid.json").write_text(json.dumps({"pid": os.getpid()}))
    state = {"state": "waiting_external", "stages": [], "source_commit": source["git_commit"]}
    control.write_status(state)

    def unchanged():
        control.check_cancel()
        if any(sha256_file(Path(p)) != h for p, h in pinned.items()):
            raise ValueError("completion execution input drift")
        if (
            source_snapshot(Path.cwd())["source_snapshot_sha256"]
            != source["source_snapshot_sha256"]
        ):
            raise ValueError("core source drift")

    try:
        state["external_terminal"] = control.wait_external(time.monotonic() + 3 * 3600)
        stages = (
            ("external_verification", "experiments/verify_nc13_external.py", 600, ()),
            ("long_query_gpu", "experiments/run_nc13_truncation.py", 600, ()),
            ("long_query_cpu_replay", "experiments/run_nc13_truncation.py", 300, ("--verify",)),
        )
        for name, script, timeout, args in stages:
            unchanged()
            if name == "long_query_gpu":
                control.require_idle_gpu()
            state["state"] = name
            control.write_status(state)
            # The same diagnostic script has a separate replay log.
            if name == "long_query_cpu_replay":
                log = ROOT / "run_nc13_truncation.log"
                log.rename(ROOT / "run_nc13_truncation_gpu.log")
            control.run_stage(script, timeout, args)
            unchanged()
            if name == "external_verification":
                control.publish(
                    Path("experiments/results/nc13r_external_verification_v1.json"),
                    "Replay completed NC13 external domains and terminal pooled contrasts",
                )
            elif name == "long_query_cpu_replay":
                control.publish(
                    Path("experiments/results/nc13_long_query_v1.json"),
                    "Measure and CPU-replay fixed-pool query retention with short controls",
                )
            state["stages"].append(name)
            control.write_status(state)
        unchanged()
        control.run_stage("experiments/report_nc13_completion.py", 120)
        state["state"] = "finished"
        try:
            control.push_completed(source["git_commit"], remote.hexdigest())
            state["publication"] = "pushed origin/main"
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            state["publication"] = "blocked; local commits preserved"
            state["push_error"] = str(exc)
        control.write_status(state)
    except BaseException as exc:
        state.update(
            state="cancelled" if isinstance(exc, InterruptedError) else "failed",
            error=type(exc).__name__,
            detail=str(exc),
        )
        control.write_status(state)
        raise


if __name__ == "__main__":
    main()
