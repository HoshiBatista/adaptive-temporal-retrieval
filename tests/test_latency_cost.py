import json
from types import SimpleNamespace

import numpy as np
import pytest

from temporalproof.evaluation.budget_pilot import BUDGETS
from temporalproof.evaluation.latency_cost import duration_matrix, freeze
from temporalproof.routing.latency_cost import (
    calibrate_cost,
    choose_cost,
    fit_cost_model,
    length_features,
    predict_costs,
)


def test_cost_features_use_character_lengths_and_actual_batch_boundaries():
    passages = ["a"] * 64 + ["b" * 10] * 36
    f = length_features("query", passages)
    assert f["query_characters"] == 5
    assert f["k100_sum_characters"] == 424
    assert f["k100_padded_characters"] == 64 + 36 * 10
    assert f["k50_padded_characters"] == 50
    with pytest.raises(ValueError):
        length_features("q", passages[:99])


def test_time_penalty_chooses_by_cost_not_pair_count_and_calibrates_monotonically():
    gains = np.array([[0, 0.1, 0.2, 0.3, 0.4], [0, 0.1, 0.2, 0.3, 0.4]])
    costs = np.array([[0, 1, 2, 10, 20], [0, 1, 2, 3, 4]], dtype=float)
    assert choose_cost(gains, costs, 0.05).tolist() == [2, 4]
    ix = np.arange(2)
    means = [costs[ix, choose_cost(gains, costs, p)].mean() for p in (0, 0.01, 0.1, 10)]
    assert means == sorted(means, reverse=True)
    for cap in (0, 1, 5, 50):
        penalty = calibrate_cost(gains, costs, cap)
        assert costs[ix, choose_cost(gains, costs, penalty)].mean() <= cap
    assert choose_cost(np.zeros((2, 5)), costs, 0).tolist() == [0, 0]


def test_cost_regression_is_portable_and_forbidden_extra_fields_do_not_affect_prediction():
    pytest.importorskip("sklearn")
    rows = [length_features("q" * i, ["a" * i] * 100) for i in range(1, 12)]
    times = np.array([[0] + [k * (1 + i) / 10000 for k in BUDGETS[1:]] for i in range(11)])
    model = json.loads(json.dumps(fit_cost_model(rows, times)))
    result = predict_costs(model, rows)
    assert np.isfinite(result).all() and (result[:, 0] == 0).all()
    assert (np.diff(result, axis=1) >= 0).all()
    poisoned = [r | {"gold_gain": -1e20, "observed_ce_seconds": 1e100} for r in rows]
    np.testing.assert_array_equal(result, predict_costs(model, poisoned))
    with pytest.raises(ValueError):
        fit_cost_model(rows, times[:2])


def test_trace_costs_reject_missing_duplicate_or_wrong_query_coverage(tmp_path):
    rows = [{"query_id": 1, "k": k, "seconds": k / 1000} for k in BUDGETS[1:]]
    path = tmp_path / "inner0.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    costs, _ = duration_matrix(tmp_path, ["inner0"], [1])
    np.testing.assert_allclose(costs, [[0, 0.01, 0.025, 0.05, 0.1]])
    with pytest.raises(ValueError, match="coverage"):
        duration_matrix(tmp_path, ["inner0"], [2])
    path.write_text("\n".join(json.dumps(r) for r in rows + [rows[0]]))
    with pytest.raises(ValueError, match="coverage"):
        duration_matrix(tmp_path, ["inner0"], [1])


def test_policy_freeze_requires_only_inner_costs_and_never_opens_outer_cost_trace(tmp_path):
    pytest.importorskip("sklearn")
    train_ids, outer_ids = [1, 2, 3, 4], [5, 6]
    records = {q: SimpleNamespace(query_ko="q" * q) for q in train_ids + outer_ids}
    texts = {d: "p" * (1 + d) for d in range(100)}

    def row(q):
        return {
            "query_id": q,
            "features": {"query_characters": q},
            "rankings": {"fast": list(range(100))},
        }

    for i, q in enumerate(train_ids):
        (tmp_path / f"inner{i}.jsonl").write_text(
            "\n".join(json.dumps({"query_id": q, "k": k, "seconds": k / 1000}) for k in BUDGETS[1:])
        )
    (tmp_path / "outer.jsonl").write_text("THIS MUST NOT BE READ BEFORE POLICIES ARE FROZEN")
    gain = {
        "feature_names": ["query_characters"],
        "statistics": [0],
        "indicators": [],
        "mean": [0],
        "scale": [1],
        "coef": [[0]] * 4,
        "intercept": [0.01, 0.02, 0.03, 0.04],
    }
    old = {"choices": {"full_25": [2, 2], "full_50": [3, 3]}}
    freeze(
        tmp_path,
        {"router_fit_ids": train_ids, "outer_ids": outer_ids},
        [row(q) for q in train_ids],
        [row(q) for q in outer_ids],
        records,
        texts,
        gain,
        old,
    )
    saved = json.loads((tmp_path / "policies.json").read_text())
    assert saved["new_outer_costs_read"] is False
    assert saved["gain_model"] == gain
    assert saved["fit_queries"] == 4
    assert saved["targets_seconds"] == {"25": 0.025, "50": 0.05}
    assert all(len(v) == 2 for v in saved["choices"].values())
