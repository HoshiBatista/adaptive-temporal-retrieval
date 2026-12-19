import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path("experiments").resolve()))
import run_nc27_training as study  # noqa: E402


def test_control_mining_excludes_positive_aliases_and_preserves_unique_counts(monkeypatch):
    row = {"query_id": 1, "positive": 0, "negatives": [1, 1, 2, 2, 3, 3, 3]}
    original = {"matched_source": [row], "matched_other": [row.copy()]}
    docs = {d: SimpleNamespace(text="positive" if d in (0, 9) else str(d)) for d in range(10)}
    records = {1: {"gold": [0]}}
    monkeypatch.setattr(study.original.pilot, "read", lambda p: original)
    monkeypatch.setattr(
        study.original, "input_data", lambda ids: (records, docs, {1: list(range(10))})
    )
    monkeypatch.setattr(
        study.np,
        "load",
        lambda p, **kw: np.eye(10) if p.name == "corpus512.npy" else np.eye(10)[:1],
    )
    result = study.schedules({"fit_ids": [1]})
    assert result["matched_source"] == [row]
    for name in ("random", "bm25", "dense", "mixed"):
        out = result[name][0]
        assert out["query_id"] == 1 and out["positive"] == 0
        assert len(out["negatives"]) == 7
        assert len(set(out["negatives"])) == 3
        assert not {0, 9} & set(out["negatives"])
