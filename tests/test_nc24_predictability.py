import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path("experiments").resolve()))
import run_nc24_predictability as study  # noqa: E402


def test_decision_freeze_never_requests_score_labels(monkeypatch):
    ids = list(range(12))
    plan = {"ids": ids, "group_of": {str(q): str(q // 2) for q in ids}}
    train = [{"features": dict.fromkeys(study.FEATURE_NAMES, float(q))} for q in ids]
    score = [{"features": dict.fromkeys(study.FEATURE_NAMES, float(q))} for q in range(4)]
    monkeypatch.setattr(study, "inputs", lambda: (plan, train, score))

    def train_only(root, selected):
        assert root == study.old.TRAIN
        assert selected == ids
        return {"fast": np.zeros(12), "global_fused": np.linspace(-0.1, 0.1, 12)}

    monkeypatch.setattr(study.old, "quality", train_only)
    result = study.decisions()
    assert result == study.decisions()
    assert len(result["shuffled"]) == 99
    assert np.asarray(result["shuffled"]).shape == (99, 4)
    assert np.isfinite(result["full"]["oof"]).all()
