import importlib.util
import subprocess
from pathlib import Path

import pytest


@pytest.fixture
def finalizer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("experiments").resolve()))
    spec = importlib.util.spec_from_file_location(
        "nc9_finalizer", "experiments/finalize_nc9_after_runs.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_replay_comparison_tolerance_and_nan_rejection(finalizer):
    finalizer.same({"x": [1.0, True, None]}, {"x": [1.0 + 1e-14, True, None]})
    for actual, expected in ((float("nan"), 1.0), ({"x": 1}, {"y": 1}), ([1], [1, 2]), (0.1, 0.2)):
        with pytest.raises(ValueError):
            finalizer.same(actual, expected)


def test_publication_guard_preserves_other_work_and_rejects_head_changes(finalizer, tmp_path):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    git("init", "--initial-branch=main")
    git("config", "user.name", "Fixture")
    git("config", "user.email", "fixture@example.invalid")
    (tmp_path / "README").write_text("fixture\n")
    git("add", "README")
    git("-c", "core.hooksPath=/dev/null", "commit", "-m", "fixture")
    head = git("rev-parse", "HEAD")
    (tmp_path / "result.json").write_text("{}\n")
    finalizer.guard(head, {"result.json"}, cwd=tmp_path)
    (tmp_path / "notes.txt").write_text("user work\n")
    with pytest.raises(ValueError, match="unexpected"):
        finalizer.guard(head, {"result.json"}, cwd=tmp_path)
    assert (tmp_path / "notes.txt").read_text() == "user work\n"
    git("add", "result.json")
    with pytest.raises(ValueError, match="staged"):
        finalizer.guard(head, {"result.json", "notes.txt"}, cwd=tmp_path)
    git("-c", "core.hooksPath=/dev/null", "commit", "-m", "user commit")
    with pytest.raises(ValueError, match="HEAD"):
        finalizer.guard(head, {"notes.txt"}, cwd=tmp_path)
