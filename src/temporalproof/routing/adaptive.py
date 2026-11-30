"""R4 adaptive fast/deep routing: version-ambiguity features, budgets and evaluation.

All features are computed before the deep path runs, from the query text and fast-stage
outputs only. Routing thresholds are fixed on the fitting set (quantiles of its scores),
so the deployable policy never sees evaluation-set scores or labels.
"""

from collections.abc import Mapping, Sequence
from itertools import combinations

import numpy as np

from temporalproof.evaluation.error_decomposition import char_trigrams, explicit_dates, jaccard
from temporalproof.routing.features import PreDeepFeatures

FEATURE_VERSION = "pre_deep_v2"
VERSION_FEATURES = (
    "top10_mean_pairwise_jaccard",
    "top10_max_pairwise_jaccard",
    "query_explicit_date_count",
    "top10_query_date_match_fraction",
)
FEATURE_NAMES = tuple(PreDeepFeatures.model_fields) + VERSION_FEATURES


def version_features(query: str, top_passages: Sequence[str]) -> dict[str, float]:
    """Near-duplicate density and explicit-date agreement among the fast top passages."""
    if len(top_passages) < 2:
        raise ValueError("version features need at least two passages")
    grams = [char_trigrams(text) for text in top_passages]
    similarities = [jaccard(a, b) for a, b in combinations(grams, 2)]
    query_dates = explicit_dates(query)
    matches = [bool(query_dates & explicit_dates(text)) for text in top_passages]
    return {
        "top10_mean_pairwise_jaccard": float(np.mean(similarities)),
        "top10_max_pairwise_jaccard": float(np.max(similarities)),
        "query_explicit_date_count": float(len(query_dates)),
        "top10_query_date_match_fraction": float(np.mean(matches)),
    }


def feature_row(base: PreDeepFeatures, extra: Mapping[str, float]) -> dict[str, float | None]:
    row: dict[str, float | None] = {
        name: None if (v := getattr(base, name)) is None else float(v)
        for name in PreDeepFeatures.model_fields
    }
    if set(extra) != set(VERSION_FEATURES):
        raise ValueError("version features are incomplete")
    return row | {name: float(extra[name]) for name in VERSION_FEATURES}


def matrix(rows: Sequence[Mapping[str, float | None]]) -> np.ndarray:
    values = [[np.nan if r[n] is None else r[n] for n in FEATURE_NAMES] for r in rows]
    result = np.asarray(values, dtype=np.float64).reshape(len(rows), len(FEATURE_NAMES))
    if np.isinf(result).any():
        raise ValueError("nonfinite feature values")
    return result


def fit_logistic(features: np.ndarray, gains: np.ndarray, *, c: float, seed: int):
    """Median imputation + missing indicators + scaling + balanced L2 logistic on gain>0."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    target = (gains > 1e-12).astype(int)
    if len(set(target)) < 2:
        raise ValueError("router fitting needs both improved and non-improved queries")
    model = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=c, class_weight="balanced", max_iter=5000, random_state=seed),
    )
    return model.fit(features, target)


def budget_threshold(fit_scores: Sequence[float], budget: float) -> float:
    """Route scores strictly above this value; fixed from the fitting distribution."""
    if not 0 < budget < 1:
        raise ValueError("budget must be strictly between 0 and 1")
    return float(np.quantile(np.asarray(fit_scores, dtype=np.float64), 1 - budget))


def route(scores: Sequence[float], threshold: float) -> np.ndarray:
    return np.asarray(scores, dtype=np.float64) > threshold


def mixed_quality(fast: np.ndarray, deep: np.ndarray, routed: np.ndarray) -> np.ndarray:
    if not fast.shape == deep.shape == routed.shape:
        raise ValueError("aligned per-query arrays required")
    return np.where(routed, deep, fast)


def random_expectation(fast: np.ndarray, deep: np.ndarray, fraction: float) -> np.ndarray:
    """Per-query expected quality when each query is routed with probability `fraction`."""
    if not 0 <= fraction <= 1:
        raise ValueError("fraction must lie in [0, 1]")
    return fast + fraction * (deep - fast)


def export_router(model, thresholds: dict[str, float]) -> dict:
    """JSON-safe parameters of the fitted pipeline; no pickle is ever written."""
    imputer = model.named_steps["simpleimputer"]
    scaler = model.named_steps["standardscaler"]
    logistic = model.named_steps["logisticregression"]
    return {
        "feature_version": FEATURE_VERSION,
        "feature_names": list(FEATURE_NAMES),
        "imputer_statistics": imputer.statistics_.tolist(),
        "indicator_features": imputer.indicator_.features_.tolist(),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "coefficients": logistic.coef_[0].tolist(),
        "intercept": float(logistic.intercept_[0]),
        "budget_thresholds": dict(thresholds),
    }


def score_router(params: dict, features: np.ndarray) -> np.ndarray:
    """Reproduce `predict_proba[:, 1]` from exported parameters with numpy only."""
    if params["feature_version"] != FEATURE_VERSION or params["feature_names"] != list(
        FEATURE_NAMES
    ):
        raise ValueError("router parameters were exported for another feature schema")
    values = np.asarray(features, dtype=np.float64)
    missing = np.isnan(values)
    statistics = np.asarray(params["imputer_statistics"])
    filled = np.where(missing, statistics, values)
    indicators = missing[:, params["indicator_features"]].astype(np.float64)
    combined = np.hstack([filled, indicators])
    scaled = (combined - np.asarray(params["scaler_mean"])) / np.asarray(params["scaler_scale"])
    logits = scaled @ np.asarray(params["coefficients"]) + params["intercept"]
    return 1 / (1 + np.exp(-logits))
