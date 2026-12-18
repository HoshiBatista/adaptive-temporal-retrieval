"""CPU replay of terminal NC13 resource recovery, including honest partial failures."""

import json
from pathlib import Path

import finalize_nc9_after_runs as verifier

from temporalproof.data.source import sha256_file

ROOT = Path("artifacts/nc13_external_safe_v1")
EXPORT = Path("experiments/results/nc13r_external_verification_v1.json")


def main():
    state = json.loads((ROOT / "status.json").read_text())
    if state["state"] not in ("finished", "failed"):
        raise ValueError("requires terminal run; user cancellation blocks follow-up")
    work = Path("artifacts/nc13r_verification_v1")
    work.mkdir(exist_ok=False)
    actual = Path("experiments/results/nc13r_external_v1.json")
    if state["state"] == "finished":
        result = json.loads(actual.read_text())
        if (
            result["variant"]["pair_truncation"] != "longest_first"
            or result["variant"]["numerical_recipe_changed"]
            or result["variant"]["e5_allocator_policy"] != "release_unused_cache_after_each_embed"
        ):
            raise ValueError("unexpected execution variant")
        result["stage"] = "NC9_EXTERNAL_CONFIRMATION"
        result["protocol_sha256"] = sha256_file(verifier.external.PROTOCOL)
        for key in ("original_NC9_protocol_reproduction", "backend", "variant"):
            result.pop(key)
        normalized = work / "normalized_for_replay.json"
        normalized.write_text(json.dumps(result))
        verifier.external.EXPORT = normalized
    verifier.external.ROOT = ROOT
    verifier.MONITOR = work
    checked = verifier.verify_external(
        {
            "state": state["state"],
            "jobs": [{"domain": d, "state": "finished"} for d in state["jobs"]],
        }
    )
    EXPORT.write_text(
        json.dumps(
            {
                "scope": "BM25S longest_first resource recovery; not official reproduction",
                "terminal": state,
                "terminal_sha256": sha256_file(ROOT / "status.json"),
                "actual_result_sha256": sha256_file(actual)
                if state["state"] == "finished"
                else None,
                "checks": checked,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
