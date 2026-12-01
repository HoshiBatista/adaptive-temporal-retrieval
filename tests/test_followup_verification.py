import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "followup_verifier", "experiments/verify_cuda_followup.py"
)
verifier = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verifier)


def test_verifier_refuses_incomplete_queue_before_reading_any_weights(tmp_path):
    root = tmp_path / "followup_queue_v1"
    root.mkdir()
    (root / "status.json").write_text(json.dumps({"state": "running", "jobs": []}))
    with pytest.raises(ValueError, match="complete frozen queue"):
        verifier.verify(tmp_path, tmp_path / "public")


def test_hash_guard_detects_modified_evidence(tmp_path):
    from temporalproof.data.source import sha256_file

    path = tmp_path / "summary.json"
    path.write_text('{"quality": 0.1}')
    expected = sha256_file(path)
    verifier.require_hash(path, expected)
    path.write_text('{"quality": 0.9}')
    with pytest.raises(ValueError, match="evidence changed"):
        verifier.require_hash(path, expected)


def test_preregistered_git_tree_reproduces_recorded_source_snapshot():
    # Committed metadata only; no ignored data, weights, network or GPU.
    data = json.loads(
        Path("experiments/results/cuda_followup_20261201/verified_manifest.json").read_text()
    )
    assert (
        verifier.git_source_digest(data["preregistered_commit"]) == data["source_snapshot_sha256"]
    )
