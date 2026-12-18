import importlib
import json
from pathlib import Path

import pytest


@pytest.mark.parametrize("terminal", ["finished", "failed"])
def test_report_preserves_terminal_failure_and_interval_scope(tmp_path, monkeypatch, terminal):
    monkeypatch.syspath_prepend(str(Path("experiments").resolve()))
    report = importlib.import_module("report_nc13_completion")
    monkeypatch.chdir(tmp_path)
    for folder in (
        "experiments/results",
        "artifacts/nc13_external_safe_v1",
        "docs/thesis",
        "docs/agent",
    ):
        Path(folder).mkdir(parents=True)

    def write(path, data):
        Path(path).write_text(json.dumps(data))

    status = {"state": terminal, "error": "TimeoutExpired"}
    statepath = Path("artifacts/nc13_external_safe_v1/status.json")
    write(statepath, status)
    api = Path("experiments/results/nc13_api_v1.json")
    write(api, {})
    write(
        "experiments/results/nc13_api_verification_v1.json",
        {"result_sha256": report.sha256_file(api)},
    )
    resultpath = Path("experiments/results/nc13r_external_v1.json")
    if terminal == "finished":
        write(
            resultpath,
            {
                "queries": 1101,
                "groups": 1097,
                "means": {"fast": {"ndcg_at_10": 0.2, "recall_at_10": 0.3, "recall_at_100": 0.5}},
                "primary_family": {
                    "P1_tuning": {"delta": 0.1, "interval": [0.05, 0.15]},
                    "P2_global": {"delta": -0.1, "interval": [-0.15, -0.05]},
                    "P3_router": {"delta": 0, "interval": [-0.05, 0.05]},
                },
                "router_fraction": 0.5,
            },
        )
    write(
        "experiments/results/nc13r_external_verification_v1.json",
        {
            "terminal": status,
            "terminal_sha256": report.sha256_file(statepath),
            "actual_result_sha256": report.sha256_file(resultpath)
            if terminal == "finished"
            else None,
            "checks": {"completed_domains_verified": {"history": {"queries": 801}}},
        },
    )
    write(
        "experiments/results/nc13_long_query_v1.json",
        {
            "means": {"head": 0.2, "head_tail": 0.2},
            "primary_head_tail_minus_head": {
                "delta": 0,
                "interval": [-0.1, 0.1],
                "gains_regressions_ties": [1, 1, 22],
            },
        },
    )
    monkeypatch.setattr(report.diagnostic, "verify", lambda: None)
    matrix = Path("docs/thesis/evidence_matrix.md")
    matrix.write_text("| Новый независимый перенос | old | old |\n| Внешний роутер против old |\n")
    current = Path("docs/agent/CURRENT_STATUS.md")
    current.write_text(
        "# TemporalProof — verified project status and agent handoff\n\nHistorical\n"
    )
    Path("docs/thesis/07_results.md").write_text(
        "Chapter\n<!-- NC13_COMPLETION_BEGIN -->pending<!-- NC13_COMPLETION_END -->\n"
    )
    commits = []
    monkeypatch.setattr(report, "publish", lambda p, title: commits.append(str(p)))
    report.main()
    text = Path("docs/nc13_completed_report.md").read_text()
    assert f"`{terminal}`" in text
    assert "native document-valid-time data gate остаётся открытым" in text
    assert "Historical" in current.read_text()
    assert len(commits) == 4
    assert "pending" not in Path("docs/thesis/07_results.md").read_text()
    if terminal == "failed":
        assert "Полного pooled результата нет" in text
        assert "TimeoutExpired" in text
        assert "failed" in matrix.read_text()
        assert "1101query" not in matrix.read_text()
    else:
        assert "Положительный эффект установлен" in text
        assert "Отрицательный эффект установлен" in text
        assert "Направление эффекта не установлено" in text


@pytest.mark.parametrize("broken_verifier", [True, False])
def test_external_failure_allows_independent_gpu_only_after_replay(
    tmp_path, monkeypatch, broken_verifier
):
    monkeypatch.syspath_prepend(str(Path("experiments").resolve()))
    queue = importlib.import_module("run_nc13_completion")
    c = queue.control
    for name in ("ROOT", "EXTERNAL", "PUBLICATIONS"):
        monkeypatch.setattr(c, name, getattr(c, name))
    monkeypatch.setattr(queue, "ROOT", tmp_path / "queue")
    monkeypatch.setattr(queue, "PINNED", ())
    monkeypatch.setattr(queue.signal, "signal", lambda *a: None)
    monkeypatch.setattr(
        queue,
        "source_snapshot",
        lambda p: {"git_dirty": False, "git_commit": "fixture", "source_snapshot_sha256": "digest"},
    )
    monkeypatch.setattr(c, "git", lambda *a: "fixture")
    monkeypatch.setattr(c, "wait_external", lambda deadline: {"state": "failed"})

    stages, gpu_checks, commits = [], [], []

    def run(script, timeout, extra=()):
        stages.append((script, extra))
        if broken_verifier:
            raise ValueError("corrupt completed domain")
        if script == "experiments/run_nc13_truncation.py" and not extra:
            (queue.ROOT / "run_nc13_truncation.log").touch()

    monkeypatch.setattr(c, "run_stage", run)
    monkeypatch.setattr(c, "publish", lambda *a: commits.append(a))
    monkeypatch.setattr(c, "require_idle_gpu", lambda: gpu_checks.append(True))
    monkeypatch.setattr(c, "push_completed", lambda *a: None)
    if broken_verifier:
        with pytest.raises(ValueError, match="corrupt completed domain"):
            queue.main()
        assert not gpu_checks and not commits
        assert json.loads((queue.ROOT / "status.json").read_text())["state"] == "failed"
    else:
        queue.main()
        assert gpu_checks == [True]
        assert len(commits) == 2
        assert stages == [
            ("experiments/verify_nc13_external.py", ()),
            ("experiments/run_nc13_truncation.py", ()),
            ("experiments/run_nc13_truncation.py", ("--verify",)),
            ("experiments/report_nc13_completion.py", ()),
        ]
        state = json.loads((queue.ROOT / "status.json").read_text())
        assert state["state"] == "finished"
        assert state["external_terminal"]["state"] == "failed"
