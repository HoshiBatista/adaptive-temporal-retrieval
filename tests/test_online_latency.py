"""Exercise complete request timing control flow with synthetic models, never a GPU."""

import json
import sys

import numpy as np
import pytest

from temporalproof.data.timelyqa import Document, QueryRecord
from temporalproof.routing.adaptive import FEATURE_NAMES, export_router, fit_logistic


@pytest.mark.parametrize("include_global", [False, True])
def test_online_bypasses_ce_and_pairs_quality_with_saved_ranks(
    tmp_path, monkeypatch, include_global
):
    torch = pytest.importorskip("torch")
    import temporalproof.evaluation.online_latency as module
    import temporalproof.retrieval.portable_encoder as enc
    import temporalproof.retrieval.portable_reranker as ce

    records = [
        QueryRecord(
            index=q,
            category="synthetic",
            query_ko=f"질문 {q}",
            answer="a",
            docs_ko=[
                Document(global_doc_id=q * 10 + i, text=f"공통 규정 문서 내용 {q} {i}")
                for i in range(3)
            ],
            gold_docs_final=[0],
            gold_docs_final_global=[q * 10],
        )
        for q in range(2)
    ]
    monkeypatch.setattr(module, "load_archive_records", lambda _: records)

    class Split:
        @classmethod
        def model_validate_json(cls, text):
            return cls()

        def query_ids(self, partition):
            assert partition == "validation"
            return [0, 1]

    monkeypatch.setattr(module, "SplitManifest", Split)

    class Encoder:
        weights_sha256 = "encoder"

        def __init__(self, *args, **kwargs):
            pass

        def encode(self, texts, **kwargs):
            return np.ones((len(texts), 2), dtype=np.float32)

    calls = []

    class Reranker:
        weights_sha256 = "ce"

        def __init__(self, *args, **kwargs):
            pass

        def score(self, query, texts, **kwargs):
            calls.append(len(texts))
            return np.arange(len(texts), dtype=float), 0.001

    class Kiwi:
        def __init__(self, docs, tokenizer):
            self.size = len(docs)

        def scores(self, query):
            return np.arange(self.size, dtype=float)

    monkeypatch.setattr(enc, "PortableE5", Encoder)
    monkeypatch.setattr(ce, "PortableCrossEncoder", Reranker)
    monkeypatch.setattr(module, "TokenizedBM25", Kiwi)
    monkeypatch.setattr(module, "KiwiTokenizer", lambda: None)
    for name in ("synchronize", "reset_peak_memory_stats"):
        monkeypatch.setattr(torch.cuda, name, lambda: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *_: "synthetic")
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 0)
    rng = np.random.default_rng(1)
    model = fit_logistic(
        rng.normal(size=(8, len(FEATURE_NAMES))), np.array([0, 1] * 4), c=1, seed=1
    )
    params = export_router(model, {"0.25": 1.0})  # no learned calls
    params["rule_thresholds"] = {"rule_near_duplicate_density": {"0.25": 1.0}}
    run = tmp_path / "r2b"
    run.mkdir()
    (run / "candidates_e5_ft_hybrid.jsonl").write_text(
        "".join(json.dumps({"query_id": q, "ranking": []}) + "\n" for q in (0, 1))
    )
    inputs = {
        "r2b": {
            "config": {
                "passage_inference_max_length": 32,
                "inference_batch_size": 2,
                "query_max_length": 16,
                "candidate_depth": 6,
                "rrf_offset": 60,
            }
        },
        "r2b_checkpoint": "s",
        "r2b_checkpoint_sha256": "encoder",
        "r3_checkpoint": "s",
        "r3_checkpoint_sha256": "ce",
        "r3": {"config": {"pair_max_length": 32, "inference_batch_size": 2}},
        "family_router": params,
        "hashes": {},
    }
    monkeypatch.setattr(module, "frozen_inputs", lambda *a, **k: inputs)
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "device": "cuda",
                "r2b_run": str(run),
                "r3_run": "b",
                "r4_run": "c",
                "grouping": "g",
                "family_router_run": "s",
                "var_alpha": 0.25,
                "family_depth": 6,
                "rerank_depth": 6,
            }
        )
    )
    out = tmp_path / "result"
    argv = ["latency", "--config", str(config), "--output-dir", str(out)]
    if include_global:
        argv.append("--include-global-fused")
    monkeypatch.setattr(sys, "argv", argv)
    module.main()
    summary = json.loads((out / "summary.json").read_text())
    rows = [json.loads(line) for line in (out / "predictions.jsonl").read_text().splitlines()]
    assert len(rows) == (12 if include_global else 10)
    for name in ("fast", "family_router", "density_rule"):
        assert summary["methods"][name]["mean_pairs"] == 0
        assert summary["methods"][name]["routed_fraction"] == 0
    assert len(calls) == (12 if include_global else 8)  # two queries, warmup + measured
    assert summary["methods"]["full_ce"]["mean_pairs"] == 6
    assert all(r["seconds"] > 0 for r in rows)

    assert summary["include_global_fused"] is include_global
    if include_global:
        from temporalproof.evaluation.var_components import component_rankings

        assert summary["methods"]["global_fused"]["mean_pairs"] == 6
        for row in rows:
            if row["method"] != "global_fused":
                continue
            head = row["fast_ranking"]
            expected = component_rankings(
                head,
                [0] * len(head),
                dict(zip(head, range(len(head)), strict=True)),
                alpha=0.25,
                touch_top=10,
                min_size=2,
            )["global_fused"]
            assert row["ranking"] == expected
