"""Development router diagnostics; gold-dependent bounds never enter policy inference."""

import numpy as np

from temporalproof.routing.adaptive import FEATURE_NAMES
from temporalproof.routing.utility import _export, _predict, feature_columns, feature_values


def group_folds(groups, seed=1729, count=5):
    unique = np.array(sorted(set(groups)))
    if len(unique) < count:
        raise ValueError("not enough independent training groups")
    np.random.default_rng(seed).shuffle(unique)
    folds = []
    for held in np.array_split(unique, count):
        score = np.isin(groups, held)
        folds.append((np.flatnonzero(~score), np.flatnonzero(score)))
    return folds


def validate_rows(rows):
    if not rows or any(set(row) != set(FEATURE_NAMES) for row in rows):
        raise ValueError("exact pre-deep feature whitelist required")


def fit_candidates(train_rows, gains, groups):
    """Only training labels accepted; OOF scores calibrate thresholds, never select arms."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    validate_rows(train_rows)
    gain = np.asarray(gains, dtype=float)
    if gain.shape != (len(train_rows),) or len(groups) != len(gain) or not np.isfinite(gain).all():
        raise ValueError("aligned finite training targets/groups required")
    folds = group_folds(groups)
    output = {}
    for name, kind, target in (
        ("gain_full", "full", gain),
        ("gain_no_temporal", "no_temporal", gain),
        ("risk_full", "full", gain + np.minimum(gain, 0)),
    ):
        names = feature_columns(kind)
        matrix = feature_values(train_rows, names)

        def fit(indices, matrix=matrix, target=target):
            return make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                StandardScaler(),
                Ridge(alpha=1),
            ).fit(matrix[indices], target[indices])

        oof = np.empty(len(gain))
        for train, score in folds:
            oof[score] = fit(train).predict(matrix[score])
        model = fit(np.arange(len(gain)))
        params = _export(model, "linear")
        if not np.allclose(_predict(params, matrix), model.predict(matrix), atol=1e-12, rtol=0):
            raise ValueError("portable ridge parity failed")
        output[name] = {
            "feature_names": names,
            "params": params,
            "thresholds": {str(b): float(np.quantile(oof, 1 - b)) for b in (0.25, 0.5, 0.75)},
        }
    return output


def predict(models, rows):
    validate_rows(rows)
    return {
        name: _predict(model["params"], feature_values(rows, model["feature_names"]))
        for name, model in models.items()
    }


def matched_top(scores, ids, count):
    score = np.asarray(scores, dtype=float)
    if score.shape != (len(ids),) or not np.isfinite(score).all() or len(set(ids)) != len(ids):
        raise ValueError("unique aligned IDs and finite scores required")
    if not 0 <= count <= len(ids):
        raise ValueError("invalid exact budget")
    order = np.lexsort((np.asarray(ids), -score))
    result = np.zeros(len(ids), dtype=bool)
    result[order[:count]] = True
    return result


def benefit_auc(scores, gains):
    scores, gains = np.asarray(scores), np.asarray(gains)
    positive = gains > 1e-12
    if not positive.any() or positive.all():
        return None
    left, right = scores[positive, None], scores[~positive][None, :]
    return float(np.mean((left > right) + 0.5 * (left == right)))


def policy_summary(fast, deep, mask, ids):
    """All outcome-dependent statistics are retrospective diagnostics, not features."""
    fast, deep, mask = np.asarray(fast), np.asarray(deep), np.asarray(mask, dtype=bool)
    if fast.shape != deep.shape or mask.shape != fast.shape or len(ids) != len(fast):
        raise ValueError("aligned quality arrays and decisions required")
    if not np.isfinite(fast).all() or not np.isfinite(deep).all():
        raise ValueError("finite quality required")
    gain = deep - fast
    fraction, count = float(mask.mean()), int(mask.sum())
    quality = fast + mask * gain
    oracle = matched_top(gain, ids, count)
    positive, negative = gain > 1e-12, gain < -1e-12
    return {
        "queries": len(fast),
        "deep_queries": count,
        "deep_fraction": fraction,
        "ce_pair_proxy_per_query": 100 * fraction,
        "ndcg_at_10": float(quality.mean()),
        "same_count_random_expected_ndcg": float((fast + fraction * gain).mean()),
        "same_count_oracle_ndcg": float((fast + oracle * gain).mean()),
        "oracle_regret": float(((oracle - mask.astype(int)) * gain).mean()),
        "selected_positive": int((mask & positive).sum()),
        "selected_negative": int((mask & negative).sum()),
        "selected_tie": int((mask & ~(positive | negative)).sum()),
        "missed_positive": int((~mask & positive).sum()),
        "missed_positive_gain_per_query": float(np.where(~mask, np.maximum(gain, 0), 0).mean()),
        "selected_harm_per_query": float(np.where(mask, np.maximum(-gain, 0), 0).mean()),
    }
