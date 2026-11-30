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
