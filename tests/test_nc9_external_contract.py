"""CPU-only complete external-domain flow with fake encoders, no weights or network."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from temporalproof.data.source import sha256_file
from temporalproof.retrieval.bm25 import Hit
from temporalproof.routing.utility import feature_columns


def test_external_domain_saves_decisions_and_ranks_before_metrics(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pq = pytest.importorskip("pyarrow.parquet")
    monkeypatch.syspath_prepend(str(Path("experiments").resolve()))
    spec = importlib.util.spec_from_file_location(
        "external_contract", "experiments/run_nc9_external.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    root = tmp_path / "run"
    root.mkdir()
    plan = {
        "e5_zero_sha256": "a",
        "e5_tuned_sha256": "b",
        "ce_zero_sha256": "c",
        "ce_tuned_sha256": "d",
    }
    for name, value in (
        ("plan.json", plan),
        ("manifest.json", {"revision": "pin"}),
        ("groups.json", {"queries": [{"domain": "history", "query_id": "q", "eligible": True}]}),
    ):
        (tmp_path / name).write_text(json.dumps(value))
    monkeypatch.setattr(module, "ROOT", root)
    monkeypatch.setattr(module, "PLAN", tmp_path / "plan.json")
    monkeypatch.setattr(module, "MANIFEST", tmp_path / "manifest.json")
    monkeypatch.setattr(module, "GROUPS", tmp_path / "groups.json")
    monkeypatch.setattr(module, "prepare", lambda: plan)
    rows = [{n: float(i) for n in feature_columns("full")} for i in range(10)]
    params = module.fit_transfer_router(rows, np.ones((10, 3)) * 0.1)
    (root / "router.json").write_text(json.dumps(params))
    (root / "final_model_manifest.json").write_text(
        json.dumps({"router_sha256": sha256_file(root / "router.json")})
    )
    docs = [{"id": f"d{i:03}", "content": f"alpha running document {i}"} for i in range(100)]
    queries = [
        {
            "id": "q",
            "query": "alpha running in 2000",
            "gold_ids": ["d000"],
            "gold_answers": [],
            "negative_ids": [],
        }
    ]

    class Table:
        def __init__(self, value):
            self.value = value

        def to_pylist(self):
            return self.value

    monkeypatch.setattr(
        pq, "read_table", lambda p: Table(docs if "documents" in str(p) else queries)
    )

    class Encoder:
        def __init__(self, *, weights, **kwargs):
            self.weights_sha256 = "a" if weights == module.DEFAULT_MODEL else "b"

        def encode(self, texts, **kwargs):
            return np.array([[1.0, (len(t) % 7) / 10, 0.0, 0.0] for t in texts], dtype=np.float32)

    class Index:
        def __init__(self, ids, vectors):
            self.ids, self.vectors = ids, vectors

        def search(self, query, k):
            scores = self.vectors @ query
            order = np.lexsort((self.ids, -scores))[:k]
            return [Hit(int(i), float(scores[i])) for i in order]

    class CE:
        def __init__(self, *, weights, **kwargs):
            self.weights_sha256 = "c" if weights is None else "d"

        def score(self, query, passages, **kwargs):
            return np.arange(len(passages), 0, -1, dtype=float), 0.0

    import temporalproof.retrieval.portable_encoder as pe
    import temporalproof.retrieval.portable_reranker as pr

    monkeypatch.setattr(pe, "PortableE5", Encoder)
    monkeypatch.setattr(pr, "PortableCrossEncoder", CE)
    monkeypatch.setattr(module, "DenseIndex", Index)
    monkeypatch.setattr(module.old.nf, "device_profile", lambda *args: {"device": "cpu_fake"})
    metric = module.ndcg_at_k

    def checked_metric(*args):
        assert (root / "history/rankings.jsonl").exists()
        assert (root / "history/predeep_decisions.jsonl").exists()
        return metric(*args)

    monkeypatch.setattr(module, "ndcg_at_k", checked_metric)
    module.domain_job("history")
    outcomes = module.old.nf.read_rows(root / "history/outcomes.jsonl")
    assert len(outcomes) == 1 and len(outcomes[0]["quality"]) == 12
    assert {"router", "margin_rule", "fixed25", "fixed50", "zero_fusion", "tuned_fusion"} <= set(
        outcomes[0]["quality"]
    )
    summary = json.loads((root / "history/summary.json").read_text())
    assert all(sha256_file(root / "history" / p) == h for p, h in summary["hashes"].items())
