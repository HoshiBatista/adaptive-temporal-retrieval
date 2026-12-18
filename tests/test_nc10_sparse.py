import importlib.util
from types import SimpleNamespace

import pytest

from temporalproof.retrieval.bm25 import Hit

SPEC = importlib.util.spec_from_file_location("nc10", "experiments/nc10_sparse.py")
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


def test_streaming_rank_preserves_boundary_ties(tmp_path):
    import sqlite3

    db = sqlite3.connect(":memory:")
    db.execute("create virtual table docs using fts5(content,tokenize='porter unicode61')")
    db.executemany(
        "insert into docs(rowid,content) values (?,?)",
        [(i + 1, "running" if i < 40 else "flowers") for i in range(50)],
    )
    expected = [
        Hit(i - 1, -s)
        for i, s in db.execute(
            "select rowid,bm25(docs) from docs where docs match ? "
            "order by bm25(docs),rowid limit 10",
            ('"runs"',),
        )
    ]
    assert m.search(db, "runs", 50, 10) == expected
    assert [h.doc_id for h in m.search(db, "absent", 50, 10)] == list(range(10))
    with pytest.raises(ValueError):
        m.search(db, "runs", 50, seconds=0)


def test_resume_and_identity_guard(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(m, "search", lambda *a, **k: calls.append(1) or [Hit(0, 1.0)])
    examples = [SimpleNamespace(id="q", query="hello")]
    path = tmp_path / "cache.jsonl"
    assert m.cached_queries(None, examples, 1, path, {"pin": 1})
    assert m.cached_queries(None, examples, 1, path, {"pin": 1})
    assert len(calls) == 1
    with pytest.raises(ValueError):
        m.cached_queries(None, examples, 1, path, {"pin": 2})
