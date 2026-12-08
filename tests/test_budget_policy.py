from itertools import permutations

import numpy as np
import pytest

from temporalproof.evaluation.budget_pilot import BUDGETS
from temporalproof.routing.adaptive import FEATURE_NAMES, VERSION_FEATURES
from temporalproof.routing.budget import (
    budget_features,
    calibrate_penalty,
    choose_budget,
    fit_budget,
    predict_gains,
    shuffled_expectation,
)
from temporalproof.routing.utility import EXCLUDED_TEMPORAL


def test_feature_ablations_cannot_include_postdeep_fields():
    assert set(budget_features("full")) == set(FEATURE_NAMES)
    assert not set(budget_features("no_temporal")) & EXCLUDED_TEMPORAL
    assert not set(budget_features("generic")) & (EXCLUDED_TEMPORAL | set(VERSION_FEATURES))
    for kind in ("outcomes", "ce_logits"):
        with pytest.raises(ValueError):
            budget_features(kind)


def test_budget_tradeoff_monotone_and_calibration_uses_no_gold():
    gains = np.random.default_rng(42).normal(size=(37, 5))
    gains[:, 0] = 0
    means = [np.array(BUDGETS)[choose_budget(gains, p)].mean() for p in (0, 0.001, 0.01, 1)]
    assert means == sorted(means, reverse=True)
    for cap in (0, 25, 50, 100):
        penalty = calibrate_penalty(gains, cap)
        assert np.array(BUDGETS)[choose_budget(gains, penalty)].mean() <= cap
    assert choose_budget(np.zeros((3, 5)), 0).tolist() == [0, 0, 0]


def test_shuffle_expectation_equals_exhaustive_permutations():
    quality = np.arange(15).reshape(3, 5) ** 2 / 200
    choices = np.array([0, 2, 4])
    exact = np.mean([quality[np.arange(3), p] for p in permutations(choices)], axis=0)
    np.testing.assert_allclose(shuffled_expectation(quality, choices), exact)


def test_missing_features_and_serialized_multi_budget_prediction():
    pytest.importorskip("sklearn")
    rows = [
        {n: float(i) if j % 3 else None for j, n in enumerate(FEATURE_NAMES)} for i in range(12)
    ]
    quality = np.column_stack([np.arange(12) * j / 100 for j in range(5)])
    model = fit_budget(rows, quality, "full")
    scores = predict_gains(model, rows)
    assert scores.shape == (12, 5)
    assert np.isfinite(scores).all()
    # Forbidden outcome fields cannot affect inference even when present in a row.
    poisoned = [r | {"ce_logits": 1e100, "gold_gain": -1e100} for r in rows]
    np.testing.assert_array_equal(scores, predict_gains(model, poisoned))
    assert scores[:, 0].tolist() == [0] * 12


@pytest.mark.parametrize(
    "gains,penalty", [([[0, 1]], 0), ([[0] * 5], -1), ([[float("nan")] * 5], 0)]
)
def test_invalid_routing_inputs_rejected(gains, penalty):
    with pytest.raises(ValueError):
        choose_budget(gains, penalty)
