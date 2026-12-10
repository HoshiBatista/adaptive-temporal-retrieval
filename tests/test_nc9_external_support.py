import importlib.util
import json

import numpy as np
import pytest

from temporalproof.routing.utility import feature_columns

SPEC = importlib.util.spec_from_file_location("ext_support", "experiments/nc9_external_support.py")
support = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(support)


def test_disk_bm25_stemming_tail_ties_and_query_escaping(tmp_path):
    db = support.build_sparse(tmp_path / "sparse.db", ["running quickly", "run quickly", "flowers"])
    hits = support.sparse_search(db, "runs", 3, 3)
    assert {h.doc_id for h in hits[:2]} == {0, 1}
    assert hits[-1].doc_id == 2 and hits[-1].score == 0
    absent = support.sparse_search(db, "notpresent", 3, 3)
    assert [(h.doc_id, h.score) for h in absent] == [(0, 0), (1, 0), (2, 0)]
    assert len(support.sparse_search(db, '" OR docs: NEAR DROP TABLE --', 3, 3)) == 3
    assert db.execute("select count(*) from docs").fetchone()[0] == 3
    db.close()
    with pytest.raises(ValueError, match="exists"):
        support.build_sparse(tmp_path / "sparse.db", ["replacement"])


def test_transfer_router_portable_and_forbidden_features_ignored():
    rows = [{name: float(i) for name in feature_columns("full")} for i in range(10)]
    params = support.fit_transfer_router(rows, [[-0.1 + i * 0.02] * 3 for i in range(10)])
    expected = support.route(params, rows)
    assert support.route(json.loads(json.dumps(params)), rows) == expected
    assert sum(expected[0]) <= 3
    mutated = [r | {"gold_ids": [999], "ce_logits": 999} for r in rows]
    assert support.route(params, mutated) == expected
    with pytest.raises(ValueError, match="training-only"):
        support.fit_transfer_router(rows, np.zeros((10, 4)))


def test_binary_metric_parity_with_unretrieved_positives():
    assert support.metric_parity()["cases"] == 50
