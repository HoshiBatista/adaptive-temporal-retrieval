import importlib.util
from pathlib import Path

import numpy as np
import pytest

from temporalproof.routing.budget import budget_features


@pytest.fixture
def analysis(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("experiments").resolve()))
    spec = importlib.util.spec_from_file_location(
        "nc9_analysis_test", "experiments/nc9_analysis.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_router_partition_never_splits_query_groups(analysis):
    ids = list(range(9))
    group = {str(q): str(q // 2) for q in ids}
    train, score = analysis.router_partition(ids, group)
    assert set(train) | set(score) == set(ids)
    assert not {group[str(q)] for q in train} & {group[str(q)] for q in score}
    assert analysis.router_partition(ids[::-1], group)[0] == train[::-1]


def test_router_fits_only_training_targets_and_predeep_allowlist(analysis):
    ids, train, score = list(range(8)), list(range(6)), [6, 7]
    features = {q: {name: 0.0 for name in budget_features("full")} for q in ids}
    gains = [[-0.1, 0.4, 0.4] for _ in train]
    policies = analysis.router_decisions(features, ids, train, score, gains)
    assert not any(policies["single_full"]["deep"])
    assert all(policies["mean_full"]["deep"])
    for q in score:
        features[q].update(gold_label=999, ce_logits=999, held_out_gain=-999)
    assert analysis.router_decisions(features, ids, train, score, gains) == policies
    assert set(policies["mean_generic"]["features"]) < set(policies["mean_no_temporal"]["features"])
    assert set(policies["mean_no_temporal"]["features"]) < set(policies["mean_full"]["features"])
    with pytest.raises(ValueError):
        analysis.router_decisions(features, ids, train, score, [[1, 2, 3]] * 8)


def test_score_router_separates_expected_single_arm_from_ensemble(analysis):
    policies = {
        f"{t}_{k}": {"prediction": [0.2, -0.2], "deep": [True, False]}
        for t in ("single", "mean")
        for k in ("generic", "no_temporal", "full")
    }
    result = analysis.score_router(policies, [0.2, 0.4], [[0.1, 0.2, 0.3], [0, 0, 0]], ["a", "b"])
    policy = result["policies"]["mean_full"]
    assert policy["mean_ndcg_at_10"] == pytest.approx(0.4)
    assert policy["deep_fraction"] == 0.5
    assert policy["mean_ce_pairs_proxy"] == 50
    assert len(result["primary_family"]) == 7
    assert all(np.isfinite(v["interval"]).all() for v in result["primary_family"].values())
    policies["mean_full"]["deep"] = [False, False]
    with pytest.raises(ValueError, match="frozen rule"):
        analysis.score_router(policies, [0.2, 0.4], [[0.1] * 3, [0] * 3], ["a", "b"])


def test_repeat_stability_includes_zero_crossings(analysis):
    result = analysis.repeat_stability([[1, 1, 1], [-1, 0, 1]])
    assert result["all_three_signs_agree_fraction"] == 0.5
    assert result["pairwise_sign_agreement"] == {"0_1": 0.5, "0_2": 0.5, "1_2": 0.5}
    with pytest.raises(ValueError):
        analysis.repeat_stability([[1, float("nan"), 1]])
