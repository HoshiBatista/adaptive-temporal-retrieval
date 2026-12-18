"""Wait for NC10, replay completed results, then measure one CUDA HTTP service."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from run_nc10_external import publish
from run_nc11_api import verify_saved

from temporalproof.data.source import sha256_file
from temporalproof.evaluation.baseline import source_snapshot

ROOT = Path("artifacts/nc11_completion_v1")
EXTERNAL = Path("artifacts/nc10_external_v1/status.json")
TERMINAL = {"finished", "failed", "stopped_by_user"}
PINNED = (
    "experiments/run_nc11_completion.py",
    "experiments/verify_nc10_external.py",
    "experiments/run_nc11_api.py",
    "docs/nc11_completion_protocol.md",
    "experiments/run_nc10_external.py",
    "experiments/run_nc9_external.py",
    "experiments/nc9_external_support.py",
    "docs/nc10_protocol.md",
    "docs/thesis/evidence_matrix.md",
)
REPORT = Path("docs/nc11_completed_report.md")
MATRIX = Path("docs/thesis/evidence_matrix.md")
CURRENT = Path("docs/agent/CURRENT_STATUS.md")
PUBLICATIONS = {
    "experiments/results/nc10_external_history_v1.json",
    "experiments/results/nc10_external_hsm_v1.json",
    "experiments/results/nc10_external_politics_v1.json",
    "experiments/results/nc10_external_v1.json",
    "experiments/results/nc11_external_verification_v1.json",
    "experiments/results/nc11_api_v1.json",
    str(REPORT),
    str(MATRIX),
    str(CURRENT),
}


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def push_completed(base, remote_hash):
    import hashlib

    if git("branch", "--show-current") != "main" or git("status", "--porcelain"):
        raise ValueError("publication blocked by branch or unrelated working changes")
    if (
        hashlib.sha256(git("remote", "get-url", "--push", "origin").encode()).hexdigest()
        != remote_hash
    ):
        raise ValueError("push destination changed")
    subprocess.run(["git", "merge-base", "--is-ancestor", base, "HEAD"], check=True)
    if git("rev-list", "--min-parents=2", f"{base}..HEAD"):
        raise ValueError("unexpected merge during deferred publication")
    for commit in git("rev-list", f"{base}..HEAD").splitlines():
        paths = set(git("diff-tree", "--no-commit-id", "--name-only", "-r", commit).splitlines())
        if not paths or not paths <= PUBLICATIONS:
            raise ValueError("unrelated commit; preserving local results without push")
    subprocess.run(["git", "push", "origin", "HEAD:refs/heads/main"], check=True, timeout=120)


def consolidate():
    external_path = Path("experiments/results/nc10_external_v1.json")
    external = json.loads(external_path.read_text())
    verified = json.loads(
        Path("experiments/results/nc11_external_verification_v1.json").read_text()
    )
    api = json.loads(Path("experiments/results/nc11_api_v1.json").read_text())
    verify_saved(api)
    if verified["actual_result_sha256"] != sha256_file(external_path):
        raise ValueError("verified external export changed")
    coverage = verified["checks"]["completed_domains_verified"]
    if sum(c["queries"] for c in coverage.values()) != external["queries"]:
        raise ValueError("verified external coverage mismatch")
    if REPORT.exists():
        raise ValueError("completion report already exists")
    lines = [
        "# NC11: external verification and real HTTP measurement",
        "",
        f"Completed {datetime.now(UTC).isoformat()}. All numbers read from verified exports.",
        f"External coverage: {external['queries']}queries / {external['groups']}groups.",
        "BM25S variant; not official TEMPO or original NC9 SQLite reproduction.",
        "Three contrasts, paired group bootstrap2000/seed1729, Bonferroni98.3333% intervals.",
        "P3 compares learned policy with its own-route-fraction random expectation;",
        "CE-pair budget proxies do not establish matched milliseconds or live savings.",
        "",
        "| External contrast | nDCG10 delta | Corrected interval | Verdict |",
        "|---|---:|---|---|",
    ]
    for name, result in external["primary_family"].items():
        lo, hi = result["interval"]
        verdict = "positive" if lo > 0 else "negative" if hi < 0 else "inconclusive"
        lines.append(f"|{name}|{result['delta']:.6f}|[{lo:.6f}, {hi:.6f}]|{verdict}|")
    lines.extend(
        [
            "",
            "| HTTP method/workload | Requests | p50 ms | p95 ms | Requests/s | CE pairs mean |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for name, result in api["methods"].items():
        if result["errors"]:
            raise ValueError("API error coverage mismatch")
        lines.append(
            f"|{name}|{result['requests']}|{result['p50_ms']:.2f}|{result['p95_ms']:.2f}|"
            f"{result['requests_per_second']:.2f}|{result['mean_ce_pairs']:.2f}|"
        )
    lines.extend(
        [
            "",
            f"Startup {api['startup_seconds']:.2f}s, measured separately. Local loopback,",
            "closed-loop validation workload, concurrency1/2, one CUDA service and serialized",
            "search engine; request wall includes queueing and JSON. No WAN, cold-cache or",
            "adaptive HTTP latency claim. Readiness memory peaks are startup-only profiles.",
            "",
            "Published native document valid-time labels remain unavailable in audited candidates.",
            "Software as_of/unknown/review_required contracts are separate evidence.",
            "Learned-router advantage and broad novelty are not established by these timings.",
            "Do not select a winner using these outcomes and call these data unseen again.",
            "",
            "Sources: [external](../experiments/results/nc10_external_v1.json),",
            "[CPU replay](../experiments/results/nc11_external_verification_v1.json),",
            "[HTTP](../experiments/results/nc11_api_v1.json),",
            "[protocol](nc11_completion_protocol.md),",
            "[evidence matrix](thesis/evidence_matrix.md).",
        ]
    )
    REPORT.write_text("\n".join(lines) + "\n")
    publish(REPORT, "Consolidate verified external evidence and real HTTP costs")
    text = MATRIX.read_text()
    before = (
        "Pending до завершения и CPU verification;",
        "Pending; отдельный замер текущих shipped methods,",
    )
    after = (
        "Завершено и проверено; см. ../nc11_completed_report.md;",
        "Измерено; см. ../nc11_completed_report.md; shipped methods,",
    )
    for old, new in zip(before, after, strict=True):
        if text.count(old) != 1:
            raise ValueError("evidence matrix changed; refusing blind replacement")
        text = text.replace(old, new)
    marker = "Pending: external learned-minus-matched-random contrast"
    if text.count(marker) != 1:
        raise ValueError("external contrast placeholder changed")
    lo, hi = external["primary_family"]["P3_router"]["interval"]
    verdict = "positive" if lo > 0 else "negative" if hi < 0 else "inconclusive"
    text = text.replace(marker, f"P3: {verdict}; см. ../nc11_completed_report.md")
    MATRIX.write_text(text)
    publish(MATRIX, "Update thesis claim matrix with completed verified measurements")
    text = CURRENT.read_text()
    title, rest = text.split("\n", 1)
    CURRENT.write_text(
        title
        + "\n\n### NC11 ordered completion verified\n\n"
        + "- NC10 external finished and per-query/aggregate CPU replay passed.\n"
        + "- Real CUDA HTTP fast/global_fused/var_ce measured at concurrency1/2;\n"
        + "  adaptive HTTP latency remains unmeasured. See docs/nc11_completed_report.md.\n"
        + "- Published native valid-time labels and adaptive HTTP integration remain open;\n"
        + f"  external P3 router contrast: {verdict}, scoped to matched-fraction random.\n"
        + "- Results/report/matrix committed separately; inspect controller status for push.\n"
        + rest
    )
    publish(CURRENT, "Record verified NC11 completion and remaining research limits")


def write_status(value):
    tmp = ROOT / "status.tmp"
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(ROOT / "status.json")


def check_cancel():
    if (ROOT / "cancel").exists():
        raise InterruptedError("completion cancelled")


def run_stage(script, timeout, extra=()):
    check_cancel()
    with (ROOT / f"{Path(script).stem}.log").open("x") as log:
        child = subprocess.Popen(
            [sys.executable, "-u", script, *extra],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        (ROOT / "child.json").write_text(json.dumps({"pid": child.pid, "script": script}))
        started = time.monotonic()
        try:
            while child.poll() is None:
                check_cancel()
                if time.monotonic() - started > timeout:
                    raise TimeoutError(f"stage deadline: {script}")
                time.sleep(1)
            if child.returncode:
                raise subprocess.CalledProcessError(child.returncode, script)
        finally:
            # Include the uvicorn descendant, even if its harness crashed first.
            try:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=10)
                finally:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            except ProcessLookupError:
                pass
            child.wait()


def wait_external(deadline):
    while True:
        check_cancel()
        state = json.loads(EXTERNAL.read_text())
        if state["state"] == "stopped_by_user":
            raise InterruptedError("external stopped by user; no subsequent GPU work")
        if state["state"] in TERMINAL:
            return state
        if time.monotonic() > deadline:
            raise TimeoutError("external wait deadline")
        time.sleep(15)


def require_idle_gpu():
    processes = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True
    ).strip()
    if processes:
        raise ValueError("GPU has another compute process; refusing benchmark overlap")


def stop(signum, frame):
    raise InterruptedError(f"completion received signal {signum}")


def main(continue_timeout_once=False):
    import hashlib

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    source = source_snapshot(Path.cwd())
    if source["git_dirty"]:
        raise ValueError("commit NC11 implementation before launch")
    ROOT.mkdir(exist_ok=False)
    remote_hash = hashlib.sha256(git("remote", "get-url", "--push", "origin").encode()).hexdigest()
    pinned = {p: sha256_file(Path(p)) for p in PINNED}
    (ROOT / "frozen_inputs.json").write_text(json.dumps({"source": source, "hashes": pinned}))
    (ROOT / "pid.json").write_text(json.dumps({"pid": os.getpid()}))
    state = {"state": "waiting_external", "stages": [], "source_commit": source["git_commit"]}
    write_status(state)

    def unchanged():
        check_cancel()
        if any(sha256_file(Path(p)) != h for p, h in pinned.items()):
            raise ValueError("NC11 execution inputs changed")
        if (
            source_snapshot(Path.cwd())["source_snapshot_sha256"]
            != source["source_snapshot_sha256"]
        ):
            raise ValueError("core source drift")

    try:
        terminal = wait_external(time.monotonic() + 4 * 3600)
        if (
            terminal["state"] == "failed"
            and terminal.get("error") == "TimeoutExpired"
            and continue_timeout_once
        ):
            unchanged()
            state.update(state="explicit_timeout_continuation", first_terminal=terminal)
            write_status(state)
            run_stage("experiments/run_nc10_external.py", 3 * 3600 + 300, ("--resume",))
            terminal = json.loads(EXTERNAL.read_text())
        if terminal["state"] != "finished":
            raise ValueError("external incomplete; later GPU stages blocked")
        state["external_terminal"] = terminal
        stages = (
            (
                "external_verification",
                "experiments/verify_nc10_external.py",
                600,
                "experiments/results/nc11_external_verification_v1.json",
                "Verify completed NC10 external ranks and pooled comparisons",
            ),
            (
                "api_measurement",
                "experiments/run_nc11_api.py",
                1800,
                "experiments/results/nc11_api_v1.json",
                "Record real CUDA HTTP latency at concurrency one and two",
            ),
        )
        for name, script, timeout, export, title in stages:
            unchanged()
            if name == "api_measurement":
                require_idle_gpu()
            state["state"] = name
            write_status(state)
            run_stage(script, timeout)
            unchanged()
            publish(Path(export), title)
            state["stages"].append({"stage": name, "export_sha256": sha256_file(Path(export))})
            write_status(state)
        consolidate()
        state["state"] = "finished"
        state["publication"] = "separate local commits"
        try:
            push_completed(source["git_commit"], remote_hash)
            state["publication"] = "pushed origin/main"
        except (ValueError, subprocess.SubprocessError) as exc:
            state["publication"] = "push blocked; local commits preserved"
            state["push_error"] = str(exc)
        write_status(state)
    except BaseException as exc:
        state.update(
            state="cancelled" if isinstance(exc, InterruptedError) else "failed",
            error=type(exc).__name__,
            detail=str(exc),
        )
        write_status(state)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--continue-timeout-once", action="store_true")
    main(parser.parse_args().continue_timeout_once)
