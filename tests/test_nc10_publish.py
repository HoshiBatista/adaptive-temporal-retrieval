import importlib.util
import subprocess

import pytest


def test_domain_commit_never_includes_other_staged_work(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("external10", "experiments/run_nc10_external.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    monkeypatch.chdir(tmp_path)

    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    git("init", "--initial-branch=main")
    git("config", "user.name", "Fixture")
    git("config", "user.email", "fixture@example.invalid")
    git("config", "core.hooksPath", "/dev/null")
    p = tmp_path / "result.json"
    p.write_text("{}\n")
    m.publish(p.relative_to(tmp_path), "fixture result")
    assert git("log", "-1", "--format=%s") == "fixture result"
    other = tmp_path / "user.txt"
    other.write_text("work")
    git("add", "user.txt")
    with pytest.raises(ValueError, match="staging"):
        m.publish(p.relative_to(tmp_path), "must not commit")
    assert git("diff", "--cached", "--name-only") == "user.txt"
