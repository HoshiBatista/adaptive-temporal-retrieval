"""CPU synthetic contract test: routing is persisted before any relevance access."""

from types import SimpleNamespace

import numpy as np

from temporalproof.data.timelyqa import Document, QueryRecord
from temporalproof.evaluation.transfer_t1 import TransferConfig, evaluate_domain
from temporalproof.routing.adaptive import FEATURE_NAMES, export_router, fit_logistic


def test_combined_transfer_saves_predictions_before_metrics(tmp_path, monkeypatch):
    import temporalproof.evaluation.transfer_t1 as module
    import temporalproof.retrieval.portable_encoder as enc
    import temporalproof.retrieval.portable_reranker as ce

    records = [
        QueryRecord(
            index=q,
            category="synthetic",
            query_ko=f"질문 {q}",
            answer="a",
            docs_ko=[
                Document(global_doc_id=q * 10 + i, text=f"공통 문서 규정 내용 {q} {i}")
                for i in range(3)
            ],
            gold_docs_final=[0],
            gold_docs_final_global=[q * 10],
        )
        for q in range(4)
    ]

    class Encoder:
        def __init__(self, *a, **k):
            self.weights_sha256 = "encoder"
            self.truncated_inputs = 0

        def encode(self, texts, **kwargs):
            return np.array(
                [[1.0, (i + 1) / len(texts)] for i in range(len(texts))], dtype=np.float32
            )

        def release_cache(self):
            pass

    class Reranker:
        def __init__(self, *a, **k):
            self.weights_sha256 = "ce"
            self.truncated_pairs = 0

        def score(self, query, texts, **kwargs):
            return np.arange(len(texts), dtype=float), 0.001

        def release_cache(self):
            pass

    class Kiwi:
        def __init__(self, documents, tokenizer):
            self.size = len(documents)

        def scores(self, query):
            return np.arange(self.size, dtype=float)

    monkeypatch.setattr(enc, "PortableE5", Encoder)
    monkeypatch.setattr(ce, "PortableCrossEncoder", Reranker)
    monkeypatch.setattr(module, "TokenizedBM25", Kiwi)
    monkeypatch.setattr(module, "KiwiTokenizer", lambda: SimpleNamespace())
    rng = np.random.default_rng(7)
    model = fit_logistic(
        rng.normal(size=(8, len(FEATURE_NAMES))), np.array([0, 1] * 4), c=1, seed=7
    )
    router = export_router(model, {"0.1": 0.7, "0.25": 0.5, "0.5": 0.3})
    router["rule_thresholds"] = {
        "rule_near_duplicate_density": {"0.1": 0.9, "0.25": 0.5, "0.5": 0.1}
    }
    inputs = {
        "r2b": {
            "config": {
                "candidate_depth": 12,
                "rrf_offset": 60,
                "passage_inference_max_length": 32,
                "query_max_length": 16,
                "inference_batch_size": 2,
            }
        },
        "r2b_checkpoint": "synthetic",
        "r2b_checkpoint_sha256": "encoder",
        "r3": {"config": {"pair_max_length": 32, "inference_batch_size": 2}},
        "r3_checkpoint": "synthetic",
        "r3_checkpoint_sha256": "ce",
        "router": router,
        "router_threshold": 0.5,
        "r4_feature_depth": 10,
        "family_router": router,
    }
    config = TransferConfig(
        r2b_run="a",
        r3_run="b",
        r4_run="c",
        grouping="g",
        device="cpu",
        var_alpha=0.25,
        family_router_run="d",
        family_depth=12,
        rerank_depth=12,
        bootstrap_samples=100,
    )
    prediction = tmp_path / "predictions.jsonl"
    original_metrics = module.metrics

    def checked_metrics(*args, **kwargs):
        assert prediction.exists() and len(prediction.read_text().splitlines()) == 4
        return original_metrics(*args, **kwargs)

    monkeypatch.setattr(module, "metrics", checked_metrics)
    summary, rows = evaluate_domain(
        "synthetic", records, inputs, config, lambda message: None, prediction_path=prediction
    )
    assert len(rows) == 4
    assert set(summary["families"]) == {
        "P1_dense_finetuning",
        "P2_deep_rerank",
        "P3_router",
        "P4_var_ce",
        "P5_family_router_random",
        "P6_family_router_density",
    }
    for curve in summary["family_router_budget_curves"].values():
        assert (
            curve["learned"]["routed_fraction"] == curve["density_matched_calls"]["routed_fraction"]
        )
