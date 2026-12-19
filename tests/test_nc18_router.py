import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path("experiments").resolve()))
from nc18_router_analysis import (  # noqa: E402
    benefit_auc,
    fit_candidates,
    group_folds,
    matched_top,
    policy_summary,
    predict,
)

from temporalproof.routing.adaptive import FEATURE_NAMES  # noqa: E402


def test_group_folds_never_split_query_groups():
    groups = [str(i // 2) for i in range(40)]
    seen = []
    for train, score in group_folds(groups):
        assert not {groups[i] for i in train} & {groups[i] for i in score}
        seen.extend(score)
    assert sorted(seen) == list(range(40))


def test_exact_budget_oracle_and_false_ce_calls_are_distinguished():
    fast, deep = [0.2, 0.6, 0.2, 0.1], [0.8, 0.2, 0.3, 0.1]
    summary = policy_summary(fast, deep, [False, True, True, False], [1, 2, 3, 4])
    assert summary["selected_positive"] == 1
    assert summary["selected_negative"] == 1
    assert summary["missed_positive"] == 1
    assert summary["same_count_oracle_ndcg"] == pytest.approx(0.45)
    assert summary["oracle_regret"] == pytest.approx(0.25)
    assert matched_top([1, 1, 1], [3, 1, 2], 1).tolist() == [False, True, False]
    assert benefit_auc([1, 1], [0.2, -0.2]) == 0.5


def test_training_only_fit_uses_portable_predeep_whitelist_and_missing_values():
    pytest.importorskip("sklearn")
    rows = [{n: float(i % 7) for n in FEATURE_NAMES} for i in range(40)]
    for row in rows:
        row["candidate_after_query_fraction"] = None
    models = fit_candidates(rows, np.linspace(-0.2, 0.2, 40), [str(i // 2) for i in range(40)])
    scores = predict(models, rows[:3])
    assert all(v.shape == (3,) and np.isfinite(v).all() for v in scores.values())
    with pytest.raises(ValueError, match="whitelist"):
        predict(models, [rows[0] | {"gain": 0.2}])
    with pytest.raises(ValueError, match="aligned"):
        fit_candidates(rows, [0.1], [str(i) for i in range(40)])


def test_policy_freeze_never_loads_score_labels(tmp_path, monkeypatch):
    pytest.importorskip("sklearn")
    module = importlib.import_module("run_nc18_router")
    train, score = tmp_path / "training", tmp_path / "scoring"
    train.mkdir()
    score.mkdir()
    train_ids, score_ids = list(range(40)), list(range(40, 60))
    plan = {
        "ids": train_ids,
        "score_ids": score_ids,
        "group_of": {str(q): str(q // 2) for q in train_ids},
    }
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))
    for path, ids in ((train, train_ids), (score, score_ids)):
        traces = [
            {
                "query_id": q,
                "features": {n: float(q % 7) for n in FEATURE_NAMES},
                "route": {"deep": bool(q % 2)},
            }
            for q in ids
        ]
        (path / "traces.jsonl").write_text("\n".join(map(json.dumps, traces)) + "\n")
    (train / "terminal.json").write_text(
        json.dumps(
            {
                "state": "finished",
                "plan_sha256": module.sha256_file(plan_path),
                "hashes": {},
            }
        )
    )

    def training_quality_only(root, ids):
        assert root == train and ids == train_ids, "score labels accessed before freeze"
        return {"fast": np.zeros(40), "global_fused": np.linspace(-0.2, 0.2, 40)}

    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "TRAIN", train)
    monkeypatch.setattr(module, "SCORE", score)
    monkeypatch.setattr(module, "PLAN", plan_path)
    monkeypatch.setattr(module, "quality", training_quality_only)
    monkeypatch.setattr(module.pilot, "check", lambda plan: None)
    monkeypatch.setattr(module.subprocess, "check_output", lambda *a, **k: "")
    module.freeze()
    frozen = json.loads((tmp_path / "frozen.json").read_text())
    assert frozen["score_gold_loaded_for_fit"] is False
    assert len(frozen["masks"]["gain_full@0.5"]) == len(score_ids)
