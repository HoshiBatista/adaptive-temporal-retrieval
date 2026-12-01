"""Portable gain/cost models trained offline; inference accepts pre-deep features only."""

import numpy as np

from temporalproof.routing.adaptive import FEATURE_NAMES, budget_threshold
from temporalproof.routing.learned import TEMPORAL_FEATURES

EXCLUDED_TEMPORAL = TEMPORAL_FEATURES | {
    "query_explicit_date_count",
    "top10_query_date_match_fraction",
}


def feature_columns(kind):
    if kind not in ("full", "no_temporal"):
        raise ValueError("unsupported feature set")
    return (
        list(FEATURE_NAMES)
        if kind == "full"
        else [n for n in FEATURE_NAMES if n not in EXCLUDED_TEMPORAL]
    )


def feature_values(rows, names):
    if not names or len(set(names)) != len(names) or not set(names) <= set(FEATURE_NAMES):
        raise ValueError("only pre-deep feature columns are permitted")
    values = np.asarray(
        [[np.nan if row[n] is None else row[n] for n in names] for row in rows], dtype=float
    )
    if values.ndim != 2 or values.shape[1] != len(names) or np.isinf(values).any():
        raise ValueError("invalid feature matrix")
    return values


def _export(model, kind):
    imputer = model.named_steps["simpleimputer"]
    scale = model.named_steps["standardscaler"]
    last = model.steps[-1][1]
    return {
        "kind": kind,
        "statistics": imputer.statistics_.tolist(),
        "indicators": imputer.indicator_.features_.tolist(),
        "mean": scale.mean_.tolist(),
        "scale": scale.scale_.tolist(),
        "coef": np.asarray(last.coef_).reshape(-1).tolist(),
        "intercept": float(np.asarray(last.intercept_).reshape(-1)[0]),
    }


def _predict(params, values):
    missing = np.isnan(values)
    filled = np.where(missing, np.asarray(params["statistics"]), values)
    expanded = np.hstack([filled, missing[:, params["indicators"]].astype(float)])
    scaled = (expanded - np.array(params["mean"])) / np.array(params["scale"])
    linear = scaled @ np.array(params["coef"]) + params["intercept"]
    if params["kind"] == "logistic":
        return 1 / (1 + np.exp(-np.clip(linear, -700, 700)))
    return linear


def predict_policy(params, rows):
    x = feature_values(rows, params["feature_names"])
    gain = _predict(params["gain"], x)
    cost = np.exp(np.clip(_predict(params["log_cost"], x), -10, 5))
    return {"utility": gain / cost, "gain": gain, "logistic": _predict(params["logistic"], x)}


def fit_policy(rows, gains, cost_seconds, *, kind, config):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    names = feature_columns(kind)
    x = feature_values(rows, names)
    gains = np.asarray(gains, dtype=float)
    cost = np.asarray(cost_seconds, dtype=float)
    if (
        len(gains) != len(x)
        or cost.shape != gains.shape
        or not np.isfinite(gains).all()
        or not np.isfinite(cost).all()
        or (cost <= 0).any()
    ):
        raise ValueError("aligned finite offline gain/cost targets required")
    target = (gains > 1e-12).astype(int)
    if len(set(target)) < 2:
        raise ValueError("routing needs both positive and non-positive gain examples")

    def pipeline(last):
        return make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            StandardScaler(),
            last,
        )

    models = {
        "gain": pipeline(Ridge(alpha=config.ridge_alpha)).fit(x, gains),
        "log_cost": pipeline(Ridge(alpha=config.ridge_alpha)).fit(x, np.log(cost)),
        "logistic": pipeline(
            LogisticRegression(
                C=config.logistic_c,
                class_weight="balanced",
                max_iter=5000,
                random_state=config.seed,
            )
        ).fit(x, target),
    }
    params = {
        "feature_names": names,
        "feature_set": kind,
        **{
            name: _export(model, "logistic" if name == "logistic" else "linear")
            for name, model in models.items()
        },
    }
    scores = predict_policy(params, rows)
    if not np.allclose(
        scores["gain"], models["gain"].predict(x), atol=1e-12, rtol=0
    ) or not np.allclose(
        scores["logistic"], models["logistic"].predict_proba(x)[:, 1], atol=1e-12, rtol=0
    ):
        raise ValueError("portable prediction parity failed")
    if not np.allclose(
        _predict(params["log_cost"], x), models["log_cost"].predict(x), atol=1e-12, rtol=0
    ):
        raise ValueError("portable cost prediction parity failed")
    params["thresholds"] = {
        method: {str(b): max(0.0, budget_threshold(score, b)) for b in config.budgets}
        for method, score in scores.items()
    }
    return params


def predeep_decisions(models, rows, ids):
    """Fixed training thresholds; returns portable pre-CE decisions for every frozen arm."""
    from temporalproof.evaluation.family_router import matched_top

    result = {}
    density = np.array([r["top10_mean_pairwise_jaccard"] for r in rows])
    for arm, sets in models["arms"].items():
        result[arm] = {}
        full = predict_policy(sets["full"], rows)
        reduced = predict_policy(sets["no_temporal"], rows)
        for budget in sets["full"]["thresholds"]["utility"]:
            learned = full["utility"] > sets["full"]["thresholds"]["utility"][budget]
            count = int(learned.sum())
            result[arm][budget] = {
                "utility": learned,
                "density_matched_calls": matched_top(density, ids, count),
                "density_frozen": density > models["density_thresholds"][budget],
                "logistic_matched_calls": matched_top(full["logistic"], ids, count),
                "no_temporal_matched_calls": matched_top(reduced["utility"], ids, count),
                "logistic": full["logistic"] > sets["full"]["thresholds"]["logistic"][budget],
                "gain": full["gain"] > sets["full"]["thresholds"]["gain"][budget],
                "no_temporal": reduced["utility"]
                > sets["no_temporal"]["thresholds"]["utility"][budget],
            }
    return result


def serial_decisions(decisions, index):
    return {
        arm: {
            budget: {name: bool(mask[index]) for name, mask in policies.items()}
            for budget, policies in curve.items()
        }
        for arm, curve in decisions.items()
    }
