import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from temporalproof.evaluation.nested_fold import score_fold
from temporalproof.routing.adaptive import FEATURE_NAMES
from temporalproof.routing.forest_budget import budget_decisions, fit_forest, predict_forest
from temporalproof.training.nested_plan import NestedConfig, load_plan, make_plan, validate_plan


def test_original_plan_stays_exact_and_new_outer_groups_are_disjoint():
    pytest.importorskip("sklearn")
    original = NestedConfig.model_validate_json(
        Path("configs/experiments/router_nested_cuda_v1.json").read_text()
    )
    old = load_plan(original)
    assert old == json.loads(Path(original.plan).read_text())
    groups = [[i, i + 100] for i in range(30)]
    a, b = [make_plan(groups, outer_fold_index=i) for i in (1, 2)]
    assert not set(a["outer_ids"]) & set(b["outer_ids"])
    for plan in (a, b):
        validate_plan(plan)
        for fold in plan["folds"][:-1]:
            assert not set(plan["outer_ids"]) & set(fold["fit_ids"])
    with pytest.raises(ValueError):
        make_plan(groups, outer_fold_index=5)


def test_portable_multioutput_forest_parity_missing_features_and_online_boundary():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(42)
    rows = [
        {
            n: (None if j % 11 == 0 else float(v))
            for j, (n, v) in enumerate(
                zip(FEATURE_NAMES, rng.normal(size=len(FEATURE_NAMES)), strict=True)
            )
        }
        for _ in range(150)
    ]
    quality = rng.uniform(0, 1, size=(150, 5))
    fitted = fit_forest(rows, quality, "full")
    model = json.loads(json.dumps(fitted))
    scores = predict_forest(model, rows)
    assert scores.shape == (150, 5) and np.isfinite(scores).all()
    assert (scores[:, 0] == 0).all()
    poisoned = [r | {"deep_logits": -1e50, "actual_gain": 1e50, "gold": 1e50} for r in rows]
    np.testing.assert_array_equal(scores, predict_forest(model, poisoned))
    wrapped = {
        "models": {
            "forest_full": {
                "algorithm": "forest",
                "parameters": model,
                "penalties": {"25": 0.001, "50": 0},
            }
        }
    }
    choices = budget_decisions(wrapped, rows)
    assert set(choices) == {"forest_full_25", "forest_full_50"}
    assert all(v.shape == (150,) for v in choices.values())
    with pytest.raises(ValueError):
        fit_forest(rows, quality[:2], "full")


def test_budget_decisions_are_persisted_before_first_expensive_score(monkeypatch, tmp_path):
    import temporalproof.evaluation.nested_fold as fold
    import temporalproof.routing.forest_budget as routing

    monkeypatch.setattr(
        routing, "budget_decisions", lambda model, features: {"forest_full_25": np.array([2])}
    )

    def deep(*args, **kwargs):
        path = tmp_path / "budget_decisions.jsonl"
        assert path.exists()
        saved = json.loads(path.read_text().strip())
        assert saved == {"query_id": 7, "choices": {"forest_full_25": 2}}
        assert (tmp_path / "predeep.jsonl").exists()
        raise RuntimeError("stop before GPU for CPU contract test")

    monkeypatch.setattr(fold, "deep_paths", deep)
    with pytest.raises(RuntimeError, match="CPU contract"):
        score_fold(
            None,
            [7],
            {7: SimpleNamespace(query_ko="q")},
            {},
            {7: list(range(100))},
            {7: {}},
            SimpleNamespace(),
            SimpleNamespace(),
            tmp_path,
            budget_models={"models": {}},
        )


def test_committed_new_plans_and_fixed_hardware_schedule():
    pytest.importorskip("sklearn")
    seen = set()
    for i in (1, 2):
        path = Path(f"configs/experiments/nc7_nested_replication_v1/outer{i}.json")
        config = NestedConfig.model_validate_json(path.read_text())
        plan = load_plan(config)
        assert config.outer_fold_index == i and config.inner_splits == 4
        assert not seen & set(plan["outer_ids"])
        seen.update(plan["outer_ids"])
        assert config.device == "cuda" and config.seed == 1729
        assert len(plan["folds"]) == 5
    assert len(seen) == 815
