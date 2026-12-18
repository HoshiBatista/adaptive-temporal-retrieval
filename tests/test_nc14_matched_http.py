import importlib
import time
from pathlib import Path


def load(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("experiments").resolve()))
    return importlib.import_module("run_nc14_matched_http")


def test_counterbalanced_orders_and_permutations_preserve_exact_budget(monkeypatch):
    module = load(monkeypatch)
    ids, deep = list(range(100)), [True] * 58 + [False] * 42
    blocks = module.workload_plan(ids, deep)
    assert blocks == module.workload_plan(ids, deep)
    for b in blocks:
        assert sorted(b["query_ids"]) == ids
        assert sum(b["shuffled_deep"].values()) == 58
    for i in range(3):
        assert {b["method_order"][i] for b in blocks} == {"adaptive", "global_fused", "shuffled"}
    assert deep == [True] * 58 + [False] * 42


def test_shuffled_client_executes_real_fast_or_global_without_using_outcomes(monkeypatch):
    module = load(monkeypatch)
    called = []

    def request(path, body):
        method = body["methods"][0]
        called.append(method)
        return {
            "results": [{"method": method, "metrics": {"ndcg_at_10": 0.5}, "items": []}],
            "ce_pairs": 100 if method == "global_fused" else 0,
            "gold": [],
        }

    monkeypatch.setattr(module.bench, "request", request)
    rows, measured = module.measure(
        [{"query_id": 1, "query": "first"}, {"query_id": 2, "query": "second"}],
        "shuffled",
        {"1": False, "2": True},
        time.monotonic() + 10,
    )
    assert called == ["fast", "global_fused"]
    assert [r["ce_pairs"] for r in rows] == [0, 100]
    assert measured["ce_pairs"] == 100
