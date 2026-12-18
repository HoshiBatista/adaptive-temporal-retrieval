"""CPU replay of completed NC12 with its actual frozen execution provenance."""

import json
from pathlib import Path

import finalize_nc9_after_runs as verifier

from temporalproof.data.source import sha256_file


def main():
    root = Path("artifacts/nc12_external_v1")
    state = json.loads((root / "status.json").read_text())
    if state["state"] != "finished":
        raise ValueError("NC12 external incomplete")
    work = Path("artifacts/nc12_verification_v1")
    work.mkdir(exist_ok=False)
    actual = Path("experiments/results/nc12_external_v1.json")
    result = json.loads(actual.read_text())
    if result["variant"]["pair_truncation"] != "longest_first":
        raise ValueError("unexpected execution variant")
    result["stage"] = "NC9_EXTERNAL_CONFIRMATION"
    result["protocol_sha256"] = sha256_file(verifier.external.PROTOCOL)
    for key in ("original_NC9_protocol_reproduction", "backend", "variant"):
        result.pop(key)
    normalized = work / "normalized_for_replay.json"
    normalized.write_text(json.dumps(result))
    verifier.external.ROOT = root
    verifier.external.EXPORT = normalized
    verifier.MONITOR = work
    checked = verifier.verify_external(
        {"state": "finished", "jobs": [{"domain": d, "state": "finished"} for d in state["jobs"]]}
    )
    Path("experiments/results/nc12_external_verification_v1.json").write_text(
        json.dumps(
            {
                "scope": "BM25S longest_first variant; not original/official reproduction",
                "actual_result_sha256": sha256_file(actual),
                "checks": checked,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
