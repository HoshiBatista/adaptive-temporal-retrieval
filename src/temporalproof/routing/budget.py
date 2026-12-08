"""Pre-deep prefix-budget prediction; gold gains are offline training targets only."""

import numpy as np

from temporalproof.evaluation.budget_pilot import BUDGETS
from temporalproof.routing.adaptive import VERSION_FEATURES
from temporalproof.routing.utility import feature_columns, feature_values


def budget_features(kind):
    if kind == "generic":
        return [n for n in feature_columns("no_temporal") if n not in VERSION_FEATURES]
    return feature_columns(kind)


def predict_gains(model, rows):
    x = feature_values(rows, model["feature_names"])
    missing = np.isnan(x)
    x = np.where(missing, model["statistics"], x)
    x = np.hstack([x, missing[:, model["indicators"]].astype(float)])
    x = (x - model["mean"]) / model["scale"]
    return np.column_stack([np.zeros(len(x)), x @ np.array(model["coef"]).T + model["intercept"]])


def fit_budget(rows, quality, kind):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    names = budget_features(kind)
    x = feature_values(rows, names)
    quality = np.asarray(quality, dtype=float)
    if quality.shape != (len(x), len(BUDGETS)) or not np.isfinite(quality).all():
        raise ValueError("aligned finite offline quality targets required")
    imputer = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    scale = StandardScaler()
    x = scale.fit_transform(imputer.fit_transform(x))
    ridge = Ridge(alpha=1).fit(x, quality[:, 1:] - quality[:, :1])
    model = {
        "feature_names": names,
        "statistics": imputer.statistics_.tolist(),
        "indicators": imputer.indicator_.features_.tolist(),
        "mean": scale.mean_.tolist(),
        "scale": scale.scale_.tolist(),
        "coef": ridge.coef_.tolist(),
        "intercept": ridge.intercept_.tolist(),
    }
    if not np.allclose(predict_gains(model, rows)[:, 1:], ridge.predict(x), atol=1e-12, rtol=0):
        raise ValueError("portable gain prediction mismatch")
    return model


def choose_budget(gains, penalty):
    gains = np.asarray(gains, dtype=float)
    if (
        gains.ndim != 2
        or gains.shape[1] != len(BUDGETS)
        or not np.isfinite(gains).all()
        or not np.isfinite(penalty)
        or penalty < 0
    ):
        raise ValueError("finite gains and nonnegative penalty required")
    return np.argmax(gains - penalty * np.array(BUDGETS), axis=1)


def calibrate_penalty(gains, cap):
    if not np.isfinite(cap) or not 0 <= cap <= max(BUDGETS) or not len(gains):
        raise ValueError("invalid calibration cap/sample")

    def cost(penalty):
        return np.array(BUDGETS)[choose_budget(gains, penalty)].mean()

    if cost(0) <= cap:
        return 0.0
    lo, hi = 0.0, 1.0
    while cost(hi) > cap:
        hi *= 2
        if not np.isfinite(hi):
            raise ValueError("cannot bracket penalty")
    for _ in range(80):
        mid = (lo + hi) / 2
        if cost(mid) <= cap:
            hi = mid
        else:
            lo = mid
    return hi


def shuffled_expectation(quality, choices):
    quality = np.asarray(quality, dtype=float)
    choices = np.asarray(choices)
    if quality.shape != (len(choices), len(BUDGETS)) or not len(choices):
        raise ValueError("aligned quality and budget choices required")
    if not np.issubdtype(choices.dtype, np.integer) or (choices < 0).any() or (choices >= 5).any():
        raise ValueError("invalid budget index")
    return quality @ (np.bincount(choices, minlength=len(BUDGETS)) / len(choices))
