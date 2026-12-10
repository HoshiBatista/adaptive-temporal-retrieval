"""Frozen conditional development analyses for matched-update CE trajectories."""

import hashlib

import numpy as np

from temporalproof.evaluation.transfer_t1 import grouped_interval_at
from temporalproof.routing.budget import budget_features
from temporalproof.routing.utility import feature_values


def router_partition(ids, group_of):
    groups = sorted(
        {str(group_of[str(q)]) for q in ids},
        key=lambda g: (hashlib.sha256(f"1729:nc9-router:{g}".encode()).digest(), g),
    )
    train_groups = set(groups[: 2 * len(groups) // 3])
    return [q for q in ids if str(group_of[str(q)]) in train_groups], [
        q for q in ids if str(group_of[str(q)]) not in train_groups
    ]


def contrast(candidate, control, groups, family):
    delta = np.asarray(candidate, dtype=float) - np.asarray(control, dtype=float)
    return {
        "delta": float(delta.mean()),
        "interval": grouped_interval_at(delta, groups, 1729, 2000, 1 - 0.05 / family),
        "interval_level": 1 - 0.05 / family,
        "gains_regressions_ties": [
            int((delta > 1e-12).sum()),
            int((delta < -1e-12).sum()),
            int((abs(delta) <= 1e-12).sum()),
        ],
    }


def repeat_stability(gains):
    values = np.asarray(gains, dtype=float)
    if values.ndim != 2 or values.shape[1] != 3 or not len(values) or not np.isfinite(values).all():
        raise ValueError("three aligned finite repeated targets required")
    signs = np.where(abs(values) <= 1e-12, 0, np.sign(values))
    return {
        "queries": len(values),
        "mean_within_query_population_std": float(values.std(axis=1).mean()),
        "all_three_signs_agree_fraction": float((signs == signs[:, :1]).all(axis=1).mean()),
        "pairwise_sign_agreement": {
            f"{a}_{b}": float((signs[:, a] == signs[:, b]).mean())
            for a, b in ((0, 1), (0, 2), (1, 2))
        },
        "scope": "three fixed optimization/mining seeds; conditional on fixed E5 and fit pool",
    }


def ridge_predictions(train_rows, score_rows, target, kind):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    names = budget_features(kind)
    model = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        StandardScaler(),
        Ridge(alpha=1),
    )
    model.fit(feature_values(train_rows, names), target)
    return model.predict(feature_values(score_rows, names)), names


def router_decisions(features, ids, train_ids, score_ids, gains):
    """No score labels accepted: only router training gains may enter fitting."""
    gains = np.asarray(gains, dtype=float)
    if gains.shape != (len(train_ids), 3) or not np.isfinite(gains).all():
        raise ValueError("exactly three finite training targets per query required")
    if set(train_ids) & set(score_ids) or set(train_ids) | set(score_ids) != set(ids):
        raise ValueError("router split mismatch")
    policies = {}
    for target, values in (("single", gains[:, 0]), ("mean", gains.mean(axis=1))):
        for kind in ("generic", "no_temporal", "full"):
            pred, names = ridge_predictions(
                [features[q] for q in train_ids], [features[q] for q in score_ids], values, kind
            )
            policies[f"{target}_{kind}"] = {
                "prediction": pred.tolist(),
                "deep": (pred > 0).tolist(),
                "features": names,
            }
    return policies


def score_router(policies, fast, gains, groups):
    """Consume frozen decisions plus offline outcomes; never re-fit or calibrate."""
    fast, gains = np.asarray(fast), np.asarray(gains)
    if gains.shape != (len(fast), 3) or not np.isfinite(gains).all():
        raise ValueError("three aligned held-out expensive-arm outcomes required")
    quality = {}
    results = {}
    for name, p in policies.items():
        pred, deep = np.asarray(p["prediction"]), np.asarray(p["deep"], dtype=bool)
        if pred.shape != fast.shape or deep.shape != fast.shape:
            raise ValueError("policy coverage mismatch")
        if not np.array_equal(deep, pred > 0):
            raise ValueError("decision differs from frozen rule")
        value = fast[:, None] + deep[:, None] * gains
        mean = value.mean(axis=1)
        rate = float(deep.mean())
        quality[name] = mean
        results[name] = {
            "mean_ndcg_at_10": float(mean.mean()),
            "per_ce_seed_ndcg_at_10": value.mean(axis=0).tolist(),
            "deep_fraction": rate,
            "mean_ce_pairs_proxy": 100 * rate,
            "target_mean_mse": float(np.mean((pred - gains.mean(axis=1)) ** 2)),
            "vs_fast_descriptive": contrast(mean, fast, groups, 1),
            "own_rate_random_expected_ndcg": float((fast + rate * gains.mean(axis=1)).mean()),
        }
    pairs = [(f"mean_{k}", f"single_{k}") for k in ("generic", "no_temporal", "full")]
    pairs += [
        (f"{t}_{b}", f"{t}_{a}")
        for t in ("single", "mean")
        for a, b in (("generic", "no_temporal"), ("no_temporal", "full"))
    ]
    return {
        "scope": "conditional additional development split; not external confirmation",
        "fast_ndcg_at_10": float(fast.mean()),
        "always_deep_mean_ndcg_at_10": float((fast[:, None] + gains).mean()),
        "policies": results,
        "primary_family": {
            f"{a}_minus_{b}": contrast(quality[a], quality[b], groups, 7) for a, b in pairs
        },
        "cost_scope": "100 pairs per deep request proxy; feature/router latency unmeasured",
        "arm_mean_scope": "mean outcomes across three single CE realizations; not logit ensemble",
    }
