"""Portable pre-deep length-cost estimates and predicted-time-constrained choices."""

import numpy as np

from temporalproof.evaluation.budget_pilot import BUDGETS

COST_FEATURES = ("query_characters",) + tuple(
    f"k{k}_{name}"
    for k in BUDGETS[1:]
    for name in ("sum_characters", "max_characters", "padded_characters")
)


def length_features(query, passages):
    if (
        not isinstance(query, str)
        or len(passages) != 100
        or any(not isinstance(p, str) for p in passages)
    ):
        raise ValueError("query text and exactly100 passage texts required")
    sizes = [len(p) for p in passages]
    result = {"query_characters": len(query)}
    for k in BUDGETS[1:]:
        lengths = sizes[:k]
        result.update(
            {
                f"k{k}_sum_characters": sum(lengths),
                f"k{k}_max_characters": max(lengths),
                f"k{k}_padded_characters": sum(
                    len(lengths[i : i + 64]) * max(lengths[i : i + 64]) for i in range(0, k, 64)
                ),
            }
        )
    return result


def cost_matrix(rows):
    values = np.asarray([[r[n] for n in COST_FEATURES] for r in rows], dtype=float)
    if (
        values.shape != (len(rows), len(COST_FEATURES))
        or not np.isfinite(values).all()
        or (values < 0).any()
    ):
        raise ValueError("finite nonnegative length features required")
    return values


def fit_cost_model(rows, seconds):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    x = cost_matrix(rows)
    seconds = np.asarray(seconds, dtype=float)
    if (
        seconds.shape != (len(x), 5)
        or not np.isfinite(seconds).all()
        or (seconds[:, 1:] <= 0).any()
        or (seconds[:, 0] != 0).any()
    ):
        raise ValueError("aligned positive measured K costs and zero K0 required")
    scaler = StandardScaler()
    x = scaler.fit_transform(x)
    ridge = Ridge(alpha=1).fit(x, np.log(seconds[:, 1:]))
    params = {
        "feature_names": list(COST_FEATURES),
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": ridge.coef_.tolist(),
        "intercept": ridge.intercept_.tolist(),
    }
    raw = x @ np.array(params["coef"]).T + params["intercept"]
    if not np.allclose(raw, ridge.predict(x), atol=1e-12, rtol=0):
        raise ValueError("portable cost regression parity failed")
    return params


def predict_costs(model, rows):
    if model["feature_names"] != list(COST_FEATURES):
        raise ValueError("cost feature schema mismatch")
    x = (cost_matrix(rows) - model["mean"]) / model["scale"]
    raw = x @ np.array(model["coef"]).T + model["intercept"]
    costs = np.maximum.accumulate(np.exp(np.clip(raw, -20, 10)), axis=1)
    return np.column_stack([np.zeros(len(x)), costs])


def choose_cost(gains, costs, penalty):
    gains, costs = np.asarray(gains, dtype=float), np.asarray(costs, dtype=float)
    if (
        gains.ndim != 2
        or gains.shape[1] != 5
        or gains.shape != costs.shape
        or not np.isfinite(gains).all()
        or not np.isfinite(costs).all()
        or (costs < 0).any()
        or (costs[:, 0] != 0).any()
        or (costs[:, 1:] <= 0).any()
        or not np.isfinite(penalty)
        or penalty < 0
    ):
        raise ValueError("aligned finite gains/positive costs and nonnegative penalty required")
    return np.argmax(gains - penalty * costs, axis=1)


def calibrate_cost(gains, costs, cap):
    if not np.isfinite(cap) or cap < 0 or not len(gains):
        raise ValueError("nonnegative target and nonempty calibration required")
    costs = np.asarray(costs, dtype=float)

    def mean_cost(penalty):
        choice = choose_cost(gains, costs, penalty)
        return costs[np.arange(len(choice)), choice].mean()

    if mean_cost(0) <= cap:
        return 0.0
    lo, hi = 0.0, 1.0
    while mean_cost(hi) > cap:
        hi *= 2
        if not np.isfinite(hi):
            raise ValueError("cannot bracket time penalty")
    for _ in range(80):
        mid = (lo + hi) / 2
        if mean_cost(mid) <= cap:
            hi = mid
        else:
            lo = mid
    return hi
