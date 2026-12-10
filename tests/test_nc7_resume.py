import importlib.util
import json
from pathlib import Path

import pytest

from temporalproof.training.nested_plan import NestedConfig

SPEC = importlib.util.spec_from_file_location("resume_nc7", "experiments/resume_nc7_20261210.py")
resume = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(resume)


def test_recover_only_complete_e5_epochs_not_partial_ce(tmp_path):
    path = tmp_path / "original.log"
    records = [
        {"epoch": i, "steps": 97, "examples": 3097, "dropped_short_pool": 0} for i in (1, 2, 3)
    ]
    path.write_text(
        "\n".join("[time] inner2: " + json.dumps(r) for r in records)
        + "\n[time] inner2: R3 training from pinned base, fixed final epoch2\n"
        + "[time] inner2: "
        + json.dumps(records[0])
    )
    assert resume.recovered_e5_epochs(path) == records
    path.write_text("[time] inner2: " + json.dumps(records[0]))
    with pytest.raises(ValueError, match="full3epoch"):
        resume.recovered_e5_epochs(path)


def test_resume_may_change_artifact_root_only():
    config = NestedConfig.model_validate_json(
        Path("configs/experiments/nc7_nested_replication_v1/outer2.json").read_text()
    )
    candidate = config.model_copy(update={"root": "artifacts/new_attempt/outer2"})
    resume.validate_root_only(config, candidate)
    for field, value in (
        ("seed", 42),
        ("alpha", 0.5),
        ("outer_fold_index", 1),
        ("inner_splits", 3),
    ):
        with pytest.raises(ValueError, match="more than artifact root"):
            resume.validate_root_only(config, candidate.model_copy(update={field: value}))
