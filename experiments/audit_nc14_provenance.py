"""Read-only committed protocol/source ledger; no inference of remote publication time."""

import hashlib
import json
import subprocess
from pathlib import Path

from temporalproof.data.source import sha256_file

EXPORT = Path("experiments/results/nc14_provenance_v1.json")
RUNS = (
    ("NC9 matched updates", "nc9_matched_steps_v1.json", "docs/nc9_protocol.md"),
    ("NC13 short GPU pilot", "nc13_gpu_profile_v1.json", "docs/nc13_protocol.md"),
    ("NC13 HTTP", "nc13_api_v1.json", "docs/nc13_protocol.md"),
    (
        "NC13 sustained allocator",
        "nc13_allocator_profile_v1.json",
        "docs/nc13_allocator_protocol.md",
    ),
)


def inspect_result(path, protocol):
    data = json.loads(path.read_text())
    source = data.get("source", data)
    revision = source.get("git_commit", source.get("source_commit"))
    if not revision:
        raise ValueError("missing recorded source commit")
    blob = subprocess.check_output(["git", "show", f"{revision}:{protocol}"])
    digest = hashlib.sha256(blob).hexdigest()
    if digest != data["protocol_sha256"]:
        raise ValueError("recorded protocol differs from recorded source tree")
    return {
        "artifact": str(path),
        "artifact_sha256": sha256_file(path),
        "recorded_source_commit": revision,
        "recorded_git_dirty": source.get("git_dirty"),
        "protocol_path": protocol,
        "protocol_sha256": digest,
        "protocol_matches_recorded_git_tree": True,
        "recorded_commit_committer_date": subprocess.check_output(
            ["git", "show", "-s", "--format=%cI", revision], text=True
        ).strip(),
        "remote_publication_before_run_established": None,
        "note": "Commit identifies bytes; Git date is not a trusted remote-publication timestamp.",
    }


def main():
    rows = [
        {"stage": name, **inspect_result(Path("experiments/results") / file, protocol)}
        for name, file, protocol in RUNS
    ]
    result = {
        "scope": "four selected committed runs; not a claim about all historical experiments",
        "runs": rows,
        "remote_publication_chronology_established": False,
        "test447_history": "M4.26 exposure precedes frozen FC; not a globally untouched test",
        "validation_history": "reused development; never promoted to fresh confirmation",
        "separate_evidence": "NC13 API helper/core/input and trace replay recorded in its verifier",
    }
    if EXPORT.exists() and json.loads(EXPORT.read_text()) != result:
        raise ValueError("refusing to overwrite a different ledger")
    EXPORT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"recorded_protocols_verified": len(rows)}))


if __name__ == "__main__":
    main()
