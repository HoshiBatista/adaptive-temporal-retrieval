import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path("experiments").resolve()))
import run_nc21_controlled as study  # noqa: E402


def test_alias_balance_filter_excludes_whole_queries_before_training(monkeypatch):
    source = [
        {"query_id": 1, "positive": p, "negatives": [1, 2, 6, 7, 8, 9, 10]} for p in (20, 21)
    ] + [{"query_id": 2, "positive": 30, "negatives": [11, 12, 6, 7, 8, 9, 10]}]
    other = [
        {"query_id": 1, "positive": p, "negatives": [3, 4, 6, 7, 8, 9, 10]} for p in (20, 21)
    ] + [{"query_id": 2, "positive": 30, "negatives": [13, 14, 6, 7, 8, 9, 10]}]
    schedules = {"matched_source": source, "matched_other": other}
    docs = {d: SimpleNamespace(text=f"distinct document {d}") for d in range(1, 31)}
    docs[1].text = docs[2].text = "exact alias"
    monkeypatch.setattr(study.original.pilot, "read", lambda _: schedules)
    monkeypatch.setattr(study.original, "input_data", lambda _: ({}, docs, {}))
    result, rejected, unequal = study.eligible({"fit_ids": [1, 2]})
    assert rejected == [1]
    assert unequal == 2
    assert all([r["query_id"] for r in rows] == [2] for rows in result.values())
