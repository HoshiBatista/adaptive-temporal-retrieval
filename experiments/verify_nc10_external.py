"""CPU replay of the new BM25S variant using the existing per-query verifier."""

import json
import subprocess
from pathlib import Path

import finalize_nc9_after_runs as verifier

from temporalproof.data.source import sha256_file
from temporalproof.evaluation.baseline import source_snapshot


def main():
    root = Path("artifacts/nc10_external_v1")
    state = json.loads((root / "status.json").read_text())
    if state["state"] not in ("finished", "failed", "stopped_by_user"):
        raise ValueError("external still active")
    work = Path("artifacts/nc11_verification_v1")
    work.mkdir(exist_ok=False)
    source = source_snapshot(Path.cwd())
    source["git_commit"] = state["source_commit"]
    paths = [
        Path("experiments/run_nc10_external.py"),
        Path("docs/nc10_protocol.md"),
        Path("experiments/run_nc9_external.py"),
        Path("experiments/nc9_external_support.py"),
    ]
    for p in [*paths, *(Path(p) for p in source["source_files_sha256"])]:
        if (
            subprocess.check_output(["git", "show", f"{state['source_commit']}:{p}"])
            != p.read_bytes()
        ):
            raise ValueError("execution source differs from recorded commit")
    frozen = {"source": source, "hashes": {str(p): sha256_file(p) for p in paths}}
    original = root / "frozen_inputs.json"
    if original.exists() and json.loads(original.read_text()) != frozen:
        raise ValueError("existing provenance mismatch")
    original.write_text(json.dumps(frozen, indent=2) + "\n")
    verifier.external.ROOT = root
    verifier.MONITOR = work
    actual = Path("experiments/results/nc10_external_v1.json")
    if state["state"] == "finished":
        result = json.loads(actual.read_text())
        result["stage"] = "NC9_EXTERNAL_CONFIRMATION"
        result["protocol_sha256"] = sha256_file(verifier.external.PROTOCOL)
        result.pop("original_NC9_protocol_reproduction")
        result.pop("backend")
        normalized = work / "normalized_for_replay.json"
        normalized.write_text(json.dumps(result))
        verifier.external.EXPORT = normalized
    terminal = {
        "state": state["state"],
        "jobs": [{"domain": d, "state": "finished"} for d in state["jobs"]],
    }
    checked = verifier.verify_external(terminal)
    out = {
        "scope": "BM25S variant per-query/aggregate CPU replay; not official protocol reproduction",
        "provenance": "terminal reconstruction checked against execution commit and summaries",
        "terminal_state": state["state"],
        "checks": checked,
        "actual_result_sha256": sha256_file(actual) if actual.exists() else None,
    }
    Path("experiments/results/nc11_external_verification_v1.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
