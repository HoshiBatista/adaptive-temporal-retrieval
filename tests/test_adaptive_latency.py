from types import SimpleNamespace

import numpy as np
import pytest

from temporalproof.evaluation import adaptive_latency as live


class FakeCE:
    def __init__(self):
        self.calls = []

    def score(self, query, passages, **kwargs):
        self.calls.append(len(passages))
        return np.arange(len(passages), dtype=float), 0.1


def model(intercepts):
    return {
        "feature_names": ["query_characters"],
        "statistics": [0],
        "indicators": [],
        "mean": [0],
        "scale": [1],
        "coef": [[0]] * 4,
        "intercept": intercepts,
    }


def inputs():
    return (
        SimpleNamespace(query_ko="query"),
        {"fast": list(range(100))},
        {d: SimpleNamespace(text=str(d)) for d in range(100)},
    )


def test_zero_budget_skips_neural_work_and_features_for_control(monkeypatch):
    monkeypatch.setattr(live, "live_features", lambda *a: pytest.fail("control extracted features"))
    ce = FakeCE()
    row = live.execute(*inputs(), ce, fixed_k=0)
    assert not ce.calls
    assert row["ranking"] == list(range(100))
    assert row["logits"] == []
    assert row["features"] is None


def test_live_policy_computes_features_before_scoring_and_runs_only_selected_pairs(monkeypatch):
    ce = FakeCE()
    calls = []

    def features(*args):
        assert not ce.calls
        calls.append(True)
        return {"query_characters": 5}

    monkeypatch.setattr(live, "live_features", features)
    # K25 is selected by the frozen model, not supplied by the caller.
    row = live.execute(*inputs(), ce, model=model([0, 1, 0, 0]), penalty=0)
    assert calls == [True]
    assert row["k"] == 25
    assert ce.calls == [25]
    assert len(row["logits"]) == 25
    assert row["ranking"][25:] == list(range(25, 100))
    assert sum(
        row[n] for n in ("feature_seconds", "router_seconds", "deep_seconds")
    ) == pytest.approx(row["seconds"])


def test_learned_skip_still_pays_feature_and_router_cost(monkeypatch):
    monkeypatch.setattr(live, "live_features", lambda *a: {"query_characters": 5})
    ce = FakeCE()
    row = live.execute(*inputs(), ce, model=model([-1] * 4), penalty=0)
    assert row["features"] == {"query_characters": 5}
    assert row["k"] == 0
    assert not ce.calls


def test_invalid_or_ambiguous_request_configuration_rejected():
    ce = FakeCE()
    for kwargs in ({}, {"fixed_k": 3}, {"model": model([0] * 4), "fixed_k": 25}):
        with pytest.raises(ValueError):
            live.execute(*inputs(), ce, **kwargs)
