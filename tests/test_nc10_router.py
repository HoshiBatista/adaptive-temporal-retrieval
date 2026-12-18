import importlib.util
from pathlib import Path

import numpy as np


def test_score_targets_cannot_change_training_or_decisions(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("experiments").resolve()))
    spec = importlib.util.spec_from_file_location("r10", "experiments/run_nc10_router.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    rng = np.random.default_rng(42)
    x = rng.normal(size=(30, 5))
    e = rng.normal(size=(30, 16))
    g = rng.normal(size=(30, 3))
    a = m.policies(x, e, g, list(range(20)), list(range(20, 30)))
    g[20:] = 999
    b = m.policies(x, e, g, list(range(20)), list(range(20, 30)))
    assert all(np.array_equal(a[k], b[k]) for k in a)
