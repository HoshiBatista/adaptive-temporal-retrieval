"""Frozen nonlinear gain baseline with JSON-only portable forest inference."""

import numpy as np

from temporalproof.routing.budget import budget_features, choose_budget, predict_gains
from temporalproof.routing.utility import feature_values


def predict_forest(model, rows):
    x = feature_values(rows, model["feature_names"])
    missing = np.isnan(x)
    x = np.where(missing, model["statistics"], x)
    x = np.hstack([x, missing[:, model["indicators"]].astype(float)])
    # sklearn's public tree predictor converts feature inputs to float32.
    x = x.astype(np.float32)
    values = np.zeros((len(x), 4))
    for tree in model["trees"]:
        left, right = np.array(tree["left"]), np.array(tree["right"])
        nodes = np.zeros(len(x), dtype=int)
        for _ in range(7):
            active = left[nodes] != -1
            if not active.any():
                break
            ix = np.flatnonzero(active)
            selected = nodes[ix]
            go_left = (
                x[ix, np.array(tree["feature"])[selected]] <= np.array(tree["threshold"])[selected]
            )
            nodes[ix] = np.where(go_left, left[selected], right[selected])
        if (left[nodes] != -1).any():
            raise ValueError("forest exceeds frozen depth")
        values += np.array(tree["value"])[nodes]
    if not model["trees"]:
        raise ValueError("empty forest")
    return np.column_stack([np.zeros(len(x)), values / len(model["trees"])])


def fit_forest(rows, quality, kind):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer

    names = budget_features(kind)
    x = feature_values(rows, names)
    quality = np.asarray(quality, dtype=float)
    if quality.shape != (len(x), 5) or not np.isfinite(quality).all():
        raise ValueError("aligned finite offline targets required")
    imputer = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    x = imputer.fit_transform(x)
    forest = RandomForestRegressor(
        n_estimators=128,
        max_depth=6,
        min_samples_leaf=20,
        max_features=1.0,
        bootstrap=True,
        random_state=1729,
        n_jobs=1,
    )
    forest.fit(x, quality[:, 1:] - quality[:, :1])
    params = {
        "feature_names": names,
        "statistics": imputer.statistics_.tolist(),
        "indicators": imputer.indicator_.features_.tolist(),
        "trees": [],
    }
    for estimator in forest.estimators_:
        tree = estimator.tree_
        params["trees"].append(
            {
                "left": tree.children_left.tolist(),
                "right": tree.children_right.tolist(),
                "feature": tree.feature.tolist(),
                "threshold": tree.threshold.tolist(),
                "value": tree.value[:, :, 0].tolist(),
            }
        )
    if not np.allclose(predict_forest(params, rows)[:, 1:], forest.predict(x), atol=1e-12, rtol=0):
        raise ValueError("portable forest prediction mismatch")
    return params


def predict_model(model, rows):
    if model["algorithm"] == "ridge":
        return predict_gains(model["parameters"], rows)
    if model["algorithm"] == "forest":
        return predict_forest(model["parameters"], rows)
    raise ValueError("unsupported frozen gain model")


def budget_decisions(models, rows):
    choices = {}
    for name, model in models["models"].items():
        gains = predict_model(model, rows)
        for cap, penalty in model["penalties"].items():
            choices[f"{name}_{cap}"] = choose_budget(gains, penalty)
    return choices
