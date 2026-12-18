import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest


@pytest.fixture
def completion(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path("experiments").resolve()))
    spec = importlib.util.spec_from_file_location(
        "completion", "experiments/run_nc11_completion.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "EXTERNAL", tmp_path / "external.json")
    return module


def test_stopped_or_cancelled_queue_never_advances(completion):
    completion.EXTERNAL.write_text(json.dumps({"state": "stopped_by_user"}))
    with pytest.raises(InterruptedError, match="no subsequent GPU"):
        completion.wait_external(float("inf"))
    (completion.ROOT / "cancel").touch()
    completion.EXTERNAL.write_text(json.dumps({"state": "finished"}))
    with pytest.raises(InterruptedError, match="cancelled"):
        completion.wait_external(float("inf"))


def test_gpu_occupied_and_timeout_fail_closed(completion, monkeypatch):
    monkeypatch.setattr(completion.subprocess, "check_output", lambda *a, **k: "123\n")
    with pytest.raises(ValueError, match="overlap"):
        completion.require_idle_gpu()
    completion.EXTERNAL.write_text(json.dumps({"state": "running"}))
    with pytest.raises(TimeoutError):
        completion.wait_external(0)


def test_stage_failure_prevents_later_gpu_stage_and_publication(completion, monkeypatch):
    monkeypatch.setattr(completion.signal, "signal", lambda *a: None)
    completion.ROOT = completion.ROOT / "new"
    monkeypatch.setattr(completion, "PINNED", ())
    monkeypatch.setattr(completion, "wait_external", lambda deadline: {"state": "finished"})
    monkeypatch.setattr(completion, "sha256_file", lambda p: "hash")
    # Keep a complete core snapshot while avoiding filesystem/model dependencies.
    monkeypatch.setattr(
        completion,
        "source_snapshot",
        lambda p: {"git_dirty": False, "git_commit": "x", "source_snapshot_sha256": "core"},
    )
    calls = []

    def fail(script, timeout):
        calls.append(script)
        raise ValueError("replay mismatch")

    monkeypatch.setattr(completion, "run_stage", fail)
    monkeypatch.setattr(completion, "publish", lambda *a: pytest.fail("must not publish"))
    monkeypatch.setattr(completion, "require_idle_gpu", lambda: pytest.fail("must not start GPU"))
    with pytest.raises(ValueError, match="replay mismatch"):
        completion.main()
    assert calls == ["experiments/verify_nc10_external.py"]
    assert json.loads((completion.ROOT / "status.json").read_text())["state"] == "failed"


def test_explicit_timeout_continuation_precedes_verification_and_api(completion, monkeypatch):
    monkeypatch.setattr(completion.signal, "signal", lambda *a: None)
    completion.ROOT = completion.ROOT / "new"
    monkeypatch.setattr(completion, "PINNED", ())
    monkeypatch.setattr(completion, "sha256_file", lambda p: "hash")
    monkeypatch.setattr(completion, "git", lambda *a: "fixture-remote")
    monkeypatch.setattr(
        completion,
        "source_snapshot",
        lambda p: {"git_dirty": False, "git_commit": "x", "source_snapshot_sha256": "core"},
    )
    monkeypatch.setattr(
        completion,
        "wait_external",
        lambda deadline: {"state": "failed", "error": "TimeoutExpired"},
    )
    calls = []

    def run(script, timeout, extra=()):
        calls.append((script, tuple(extra)))
        if extra == ("--resume",):
            completion.EXTERNAL.write_text(json.dumps({"state": "finished"}))

    monkeypatch.setattr(completion, "run_stage", run)
    monkeypatch.setattr(completion, "publish", lambda *a: None)
    monkeypatch.setattr(completion, "require_idle_gpu", lambda: None)
    monkeypatch.setattr(completion, "consolidate", lambda: None)
    monkeypatch.setattr(completion, "push_completed", lambda *a: None)
    completion.main(continue_timeout_once=True)
    assert calls == [
        ("experiments/run_nc10_external.py", ("--resume",)),
        ("experiments/verify_nc10_external.py", ()),
        ("experiments/run_nc11_api.py", ()),
    ]
    assert json.loads((completion.ROOT / "status.json").read_text())["state"] == "finished"


def test_deferred_push_rejects_unrelated_commits_without_losing_them(
    completion, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)

    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    git("init", "--initial-branch=main")
    git("config", "user.name", "Fixture")
    git("config", "user.email", "fixture@example.invalid")
    git("config", "commit.gpgsign", "false")
    git("config", "core.hooksPath", "/dev/null")
    git("remote", "add", "origin", "ssh://example.invalid/research")
    (tmp_path / "README").write_text("base\n")
    git("add", "README")
    git("commit", "-m", "base")
    base = git("rev-parse", "HEAD")
    (tmp_path / "notes").write_text("unrelated work\n")
    git("add", "notes")
    git("commit", "-m", "user work")
    head = git("rev-parse", "HEAD")
    remote = hashlib.sha256(b"ssh://example.invalid/research").hexdigest()
    with pytest.raises(ValueError, match="unrelated commit"):
        completion.push_completed(base, remote)
    assert git("rev-parse", "HEAD") == head
    assert (tmp_path / "notes").read_text() == "unrelated work\n"


def test_report_preserves_interval_verdicts_and_measured_scope(completion, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(completion, "verify_saved", lambda out: None)
    results = tmp_path / "experiments/results"
    results.mkdir(parents=True)
    (tmp_path / "docs/thesis").mkdir(parents=True)
    (tmp_path / "docs/agent").mkdir(parents=True)
    external_path = results / "nc10_external_v1.json"
    external_path.write_text(
        json.dumps(
            {
                "queries": 4,
                "groups": 3,
                "primary_family": {
                    "P1_tuning": {"delta": 0.01, "interval": [-0.01, 0.02]},
                    "P2_global": {"delta": -0.1, "interval": [-0.2, -0.01]},
                    "P3_router": {"delta": 0.01, "interval": [0.001, 0.03]},
                },
            }
        )
    )
    (results / "nc11_external_verification_v1.json").write_text(
        json.dumps(
            {
                "actual_result_sha256": completion.sha256_file(external_path),
                "checks": {"completed_domains_verified": {"example": {"queries": 4}}},
            }
        )
    )
    (results / "nc11_api_v1.json").write_text(
        json.dumps(
            {
                "startup_seconds": 1,
                "methods": {
                    "fast_c1": {
                        "requests": 100,
                        "p50_ms": 7,
                        "p95_ms": 11,
                        "requests_per_second": 10,
                        "mean_ce_pairs": 0,
                        "errors": 0,
                    }
                },
            }
        )
    )
    completion.MATRIX.write_text(
        "Pending до завершения и CPU verification;\n"
        "Pending; отдельный замер текущих shipped methods,\n"
        "Pending: external learned-minus-matched-random contrast\n"
    )
    completion.CURRENT.write_text("# Status\n\nHistorical evidence\n")
    commits = []
    monkeypatch.setattr(completion, "publish", lambda p, title: commits.append(p))
    completion.consolidate()
    report = completion.REPORT.read_text()
    assert "|P1_tuning|0.010000|[-0.010000, 0.020000]|inconclusive|" in report
    assert "|P2_global|-0.100000|[-0.200000, -0.010000]|negative|" in report
    assert "|P3_router|0.010000|[0.001000, 0.030000]|positive|" in report
    assert "adaptive HTTP latency claim" in report
    assert "P3: positive" in completion.MATRIX.read_text()
    assert "Historical evidence" in completion.CURRENT.read_text()
    assert commits == [completion.REPORT, completion.MATRIX, completion.CURRENT]
