import importlib.util
import json

import pytest

SPEC = importlib.util.spec_from_file_location("api_measure", "experiments/run_nc11_api.py")
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


def test_independent_gate_preserves_external_status_and_blocks_active_or_user_stopped(monkeypatch):
    state = {"state": "failed", "error": "TimeoutExpired"}
    with pytest.raises(ValueError):
        m.dependency_gate(state)
    monkeypatch.setattr(m, "REQUIRE_EXTERNAL", False)
    m.dependency_gate(state)
    assert state == {"state": "failed", "error": "TimeoutExpired"}
    for status in ("running", "stopped_by_user", "unknown"):
        with pytest.raises(ValueError):
            m.dependency_gate({"state": status})


def test_http_measure_preserves_workload_and_single_method():
    def call(path, body):
        assert path == "/api/search"
        assert body["domain"] == "company_policies"
        return {
            "results": [{"method": body["methods"][0]}],
            "ce_pairs": 100,
            "timings_ms": {"total": 1},
        }

    rows, result = m.measure(
        call, [{"query": "x", "query_id": i} for i in range(10)], "global_fused", 2
    )
    assert [r["query_id"] for r in rows] == list(range(10))
    assert result["requests"] == 10 and result["concurrency"] == 2
    assert result["mean_ce_pairs"] == 100 and result["p95_ms"] >= result["p50_ms"] > 0
    assert result["requests_per_second"] > 0
    with pytest.raises(ValueError):
        m.measure(
            lambda *a: {"results": [{"method": "wrong"}]},
            [{"query": "x", "query_id": 0}],
            "fast",
            1,
        )


def test_cpu_replay_detects_corrupted_trace_and_wrong_quantile(tmp_path):
    ids = list(range(100))
    out = {"query_ids": ids, "raw_trace_sha256": {}, "methods": {}}
    for method in ("fast", "global_fused", "var_ce"):
        for concurrency in (1, 2):
            path = tmp_path / f"{method}_c{concurrency}.json"
            path.write_text(
                json.dumps([{"query_id": q, "seconds": 0.001, "ce_pairs": 0} for q in ids])
            )
            out["raw_trace_sha256"][path.name] = m.sha256_file(path)
            out["methods"][path.stem] = {
                "requests": 100,
                "p50_ms": 1,
                "p95_ms": 1,
                "wall_seconds": 1,
                "requests_per_second": 100,
                "mean_ce_pairs": 0,
                "errors": 0,
            }
    assert m.verify_saved(out, tmp_path)["requests_verified"] == 600
    out["methods"]["fast_c1"]["p95_ms"] = 2
    with pytest.raises(ValueError, match="aggregate replay"):
        m.verify_saved(out, tmp_path)
    out["methods"]["fast_c1"]["p95_ms"] = 1
    (tmp_path / "fast_c1.json").write_text("[]")
    with pytest.raises(ValueError, match="trace hash"):
        m.verify_saved(out, tmp_path)
    # A self-consistent file hash must not hide an incorrect quality/cost aggregate.
    path = tmp_path / "fast_c1.json"
    rows = [{"query_id": q, "seconds": 0.001, "ce_pairs": 0} for q in ids]
    rows[0].update(gold=[1], ranking=[1], metrics={"ndcg_at_10": 0.5, "recall_at_10": 1})
    path.write_text(json.dumps(rows))
    out["raw_trace_sha256"][path.name] = m.sha256_file(path)
    with pytest.raises(ValueError, match="quality replay"):
        m.verify_saved(out, tmp_path)
    rows[0]["metrics"]["ndcg_at_10"] = 1
    rows[0]["routing"] = {"required_ce_pairs": 100}
    path.write_text(json.dumps(rows))
    out["raw_trace_sha256"][path.name] = m.sha256_file(path)
    with pytest.raises(ValueError, match="CE execution"):
        m.verify_saved(out, tmp_path)
