import json
from pathlib import Path

import pytest

from temporalproof.evaluation.var_ce import VarCeConfig, families_to_score, family_rerank


def test_only_families_touching_top_k_with_enough_members_are_scored():
    labels = [1, 2, 1, 3, 2, 4, 4]
    assert families_to_score(labels, touch_top=2, min_size=2) == {1, 2}
    assert families_to_score(labels, touch_top=4, min_size=2) == {1, 2}
    assert families_to_score(labels, touch_top=7, min_size=2) == {1, 2, 4}


def test_deep_version_is_promoted_into_its_family_slot_and_others_stay():
    ranking = [10, 20, 30, 11, 40, 12]
    labels = [1, 2, 3, 1, 4, 1]
    out = family_rerank(ranking, labels, {1}, {10: 0.1, 11: 0.2, 12: 0.9})
    assert out == [12, 20, 30, 11, 40, 10]
    assert [out[i] for i in (1, 2, 4)] == [20, 30, 40]


def test_scores_outside_selected_families_are_rejected():
    with pytest.raises(ValueError):
        family_rerank([1, 2], [1, 2], {1}, {2: 0.5})


def test_committed_config_is_valid_and_pre_declares_tau():
    config = VarCeConfig.model_validate(
        json.loads(Path("configs/experiments/var_ce_v1.json").read_text())
    )
    assert config.tau == 0.5 and config.touch_top == 10 and config.family_depth == 100


def test_fusion_endpoints_reproduce_ce_and_fast_orders():
    from temporalproof.evaluation.var_ce import fused_scores

    ranking = [10, 20, 11, 12]
    labels = [1, 2, 1, 1]
    ce = {10: 0.1, 11: 0.5, 12: 0.9}
    pure = fused_scores(ranking, labels, ce, 1.0)
    assert sorted(ce, key=lambda d: -pure[d]) == [12, 11, 10]
    fast = fused_scores(ranking, labels, ce, 0.0)
    assert sorted(ce, key=lambda d: -fast[d]) == [10, 11, 12]
    with pytest.raises(ValueError):
        fused_scores(ranking, labels, ce, 1.5)


def test_v2_config_declares_the_alpha_grid_and_v1_stays_pure_ce():
    v1 = VarCeConfig.model_validate_json(Path("configs/experiments/var_ce_v1.json").read_text())
    v2 = VarCeConfig.model_validate_json(Path("configs/experiments/var_ce_v2.json").read_text())
    assert v1.alphas == (1.0,)
    assert v2.alphas == (0.25, 0.5, 0.75, 1.0) and v2.tau == v1.tau
