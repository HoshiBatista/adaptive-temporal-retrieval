import numpy as np
import pytest

from temporalproof.data.timelyqa import Document
from temporalproof.evaluation.router_r4 import RouterR4Config, policy_outcome, rule_scores
from temporalproof.retrieval.bm25 import Hit
from temporalproof.routing.adaptive import (
    FEATURE_NAMES,
    VERSION_FEATURES,
    budget_threshold,
    export_router,
    feature_row,
    fit_logistic,
    matrix,
    mixed_quality,
    random_expectation,
    route,
    score_router,
    version_features,
)
from temporalproof.routing.features import extract_features


def test_version_features_measure_near_duplicates_and_date_agreement():
    query = "2022년 6월 1일 이후 휴직 규정은?"
    passages = [
        "2022년 6월 1일부터 적용되는 휴직 규정",
        "2021년 1월 1일부터 적용되는 휴직 규정",
        "전혀 다른 연차 문서",
    ]
    features = version_features(query, passages)
    assert features["query_explicit_date_count"] == 1.0
    assert features["top10_query_date_match_fraction"] == pytest.approx(1 / 3)
    assert features["top10_max_pairwise_jaccard"] > features["top10_mean_pairwise_jaccard"] > 0


def test_version_features_need_two_passages():
    with pytest.raises(ValueError):
        version_features("q", ["only one"])


def _base():
    docs = {i: Document(global_doc_id=i, text=f"문서 {i}") for i in range(1, 4)}
    hits = [Hit(1, 3.0), Hit(2, 2.0), Hit(3, 1.0)]
    return extract_features("질문", None, hits, hits, hits, docs)


def test_feature_rows_keep_missing_values_as_nan_and_full_column_order():
    row = feature_row(_base(), dict.fromkeys(VERSION_FEATURES, 0.5))
    assert list(row) == list(FEATURE_NAMES)
    values = matrix([row])
    assert values.shape == (1, len(FEATURE_NAMES))
    assert np.isnan(values[0, FEATURE_NAMES.index("candidate_after_query_fraction")])


def test_feature_row_rejects_incomplete_version_features():
    with pytest.raises(ValueError):
        feature_row(_base(), {"top10_mean_pairwise_jaccard": 0.1})


def test_budget_threshold_routes_the_requested_fit_fraction():
    fit = np.arange(100, dtype=float)
    threshold = budget_threshold(fit, 0.25)
    assert route(fit, threshold).mean() == pytest.approx(0.25, abs=0.01)
    with pytest.raises(ValueError):
        budget_threshold(fit, 1.0)


def test_mixed_quality_and_random_expectation():
    fast, deep = np.array([0.2, 0.5]), np.array([0.6, 0.1])
    assert mixed_quality(fast, deep, np.array([True, False])).tolist() == [0.6, 0.5]
    assert random_expectation(fast, deep, 0.5).tolist() == pytest.approx([0.4, 0.3])


def test_policy_outcome_compares_with_matched_random_and_reports_latency():
    fast = np.array([0.2, 0.5, 0.3, 0.3])
    deep = np.array([0.6, 0.1, 0.3, 0.3])
    seconds = np.array([1.0, 1.0, 1.0, 1.0])
    routed = np.array([True, False, False, False])
    result = policy_outcome(fast, deep, seconds, routed, ["a", "b", "c", "d"], RouterR4Config())
    assert result["routed_fraction"] == 0.25
    assert result["added_deep_ms_per_query"] == pytest.approx(250.0)
    assert result["vs_fast"]["delta"] == pytest.approx(0.1)
    # Random at 25% gains 0.25 * mean(deep - fast) = 0.25 * 0 = 0 on average.
    assert result["vs_random_same_fraction"]["delta"] == pytest.approx(0.1)
    assert result["share_of_all_deep_gain"] is None


def test_logistic_router_learns_a_separable_signal_and_needs_both_classes():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, len(FEATURE_NAMES)))
    x[:5, 0] = np.nan
    gains = np.where(x[:, 3] > 0, 0.2, -0.1)
    model = fit_logistic(x, gains, c=1.0, seed=1)
    scores = model.predict_proba(x)[:, 1]
    assert scores[gains > 0].mean() > scores[gains < 0].mean()
    with pytest.raises(ValueError, match="both"):
        fit_logistic(x, np.zeros(60), c=1.0, seed=1)


def test_rule_scores_route_low_margin_high_duplication_and_dates():
    rows = [
        {
            "hybrid_relative_margin": 0.1,
            "top10_mean_pairwise_jaccard": 0.9,
            "query_explicit_date_count": 2.0,
        },
        {
            "hybrid_relative_margin": 0.9,
            "top10_mean_pairwise_jaccard": 0.1,
            "query_explicit_date_count": 0.0,
        },
    ]
    scores = rule_scores(rows)
    assert all(values[0] > values[1] for values in scores.values())


def test_exported_router_reproduces_sklearn_probabilities():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(80, len(FEATURE_NAMES)))
    x[::7, 2] = np.nan
    gains = np.where(x[:, 5] + 0.3 * x[:, 1] > 0, 0.1, -0.1)
    model = fit_logistic(x, gains, c=1.0, seed=3)
    params = export_router(model, {"0.25": 0.5})
    probe = rng.normal(size=(20, len(FEATURE_NAMES)))
    probe[0, 2] = np.nan
    assert score_router(params, probe) == pytest.approx(model.predict_proba(probe)[:, 1])
    json_round_trip = __import__("json").loads(__import__("json").dumps(params))
    assert score_router(json_round_trip, probe) == pytest.approx(model.predict_proba(probe)[:, 1])


def test_router_scoring_refuses_another_feature_schema():
    with pytest.raises(ValueError):
        score_router({"feature_version": "other", "feature_names": []}, np.zeros((1, 1)))
