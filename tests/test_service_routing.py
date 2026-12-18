import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from service_fakes import make_engine

from temporalproof.routing.adaptive import FEATURE_NAMES
from temporalproof.service.api import create_app
from temporalproof.service.deployment import FrozenRouter, LinearPolicy
from temporalproof.service.engine import Query
from temporalproof.service.settings import ServiceSettings


def params(intercept):
    n = len(FEATURE_NAMES)
    return {
        "kind": "linear",
        "feature_names": list(FEATURE_NAMES),
        "statistics": [0.0] * n,
        "indicators": [],
        "mean": [0.0] * n,
        "scale": [1.0] * n,
        "coef": [0.0] * n,
        "intercept": intercept,
        "threshold": 0.0,
        "margin_threshold": 0.1,
    }


def policy(intercept):
    return FrozenRouter(LinearPolicy.model_validate(params(intercept)), "a" * 64)


@pytest.mark.parametrize("deep", [False, True])
def test_router_decides_before_ce_and_really_skips_or_uses_the_same_deep_ranking(deep):
    engine = make_engine()
    engine.router = policy(1 if deep else -1)
    decisions = []
    decide = engine.router.decide
    score = engine.reranker.score

    def observe(method, query, features):
        assert set(features) == set(FEATURE_NAMES)
        assert features["query_insertion_known"] == 0
        result = decide(method, query, features)
        decisions.append(result)
        return result

    def rerank(query, passages):
        assert decisions, "routing must freeze before any CE execution"
        return score(query, passages)

    engine.router.decide = observe
    engine.reranker.score = rerank
    out = engine.search("company_policies", "2022년 6월 연차 일수", ["adaptive"], query_id=10)
    control = make_engine().search(
        "company_policies", "2022년 6월 연차 일수", ["global_fused" if deep else "fast"]
    )
    assert out.rankings["adaptive"] == next(iter(control.rankings.values()))
    assert engine.reranker.pairs == (6 if deep else 0)
    assert out.routing["adaptive"]["required_ce_pairs"] == (6 if deep else 0)
    assert out.routing["adaptive"]["deep"] == deep
    assert "routing" in out.timings_ms
    index = engine.domain("company_policies")
    original = index.queries[10]
    index.queries[10] = Query(10, original.text, original.category, frozenset({6}), "validation")
    changed = engine.search("company_policies", original.text, ["adaptive"], query_id=10)
    assert changed.routing == out.routing  # changed labels can affect metrics, never routing


def test_requested_deep_methods_share_ce_and_random_control_is_repeatable():
    engine = make_engine()
    engine.router = policy(1)
    out = engine.search("company_policies", "q", ["adaptive", "global_fused", "full_ce"])
    assert engine.reranker.pairs == 6
    assert out.rankings["adaptive"] == out.rankings["global_fused"]
    assert engine.router.decide("random_route", "q", None) == engine.router.decide(
        "random_route", "q", None
    )


def test_http_adaptive_contract_and_explicit_deployment_setting():
    engine = make_engine()
    engine.router = policy(-1)
    settings = ServiceSettings.from_env(
        {"TP_PIPELINE_MANIFEST": "configs/pipeline.json", "TP_DB_URL": "none"}
    )
    assert str(settings.pipeline_manifest) == "configs/pipeline.json"
    with TestClient(create_app(lambda p: engine, settings, background=False)) as client:
        result = client.post(
            "/api/search",
            json={"query": "q", "domain": "company_policies", "methods": ["adaptive"]},
        )
        assert result.status_code == 200
        body = result.json()
        assert body["ce_pairs"] == 0 and body["routing"]["adaptive"]["deep"] is False
        assert body["routing"]["adaptive"]["policy_sha256"] == "a" * 64
        assert "adaptive" in client.get("/api/domains").json()[0]["methods"]


def test_policy_rejects_label_columns_bad_dimensions_and_nonfinite_parameters():
    for update in (
        {"feature_names": ["gold_ndcg"] * len(FEATURE_NAMES)},
        {"coef": [1.0]},
        {"scale": [0.0] * len(FEATURE_NAMES)},
        {"threshold": float("nan")},
        {"outcome": 1},
    ):
        with pytest.raises(ValidationError):
            LinearPolicy.model_validate(params(0) | update)


def test_frozen_policy_matches_existing_portable_linear_predictions():
    from temporalproof.routing.utility import _predict, feature_values

    raw = params(0.1)
    raw["coef"][0] = 0.5
    router = FrozenRouter(LinearPolicy.model_validate(raw), "b" * 64)
    features = {name: None for name in FEATURE_NAMES}
    features[FEATURE_NAMES[0]] = 5.0
    expected = _predict(raw, feature_values([features], FEATURE_NAMES))[0]
    assert np.isclose(router.decide("adaptive", "q", features)["score"], expected)
    assert json.dumps(router.decide("random_route", "q", None))


def test_frozen_loader_rejects_checkpoint_mismatch_without_fallback(monkeypatch):
    from types import SimpleNamespace

    import temporalproof.retrieval.portable_encoder as pe
    import temporalproof.retrieval.portable_reranker as pr
    from temporalproof.service.loader import _Encoder, _Reranker

    deployment = SimpleNamespace(
        candidate_depth=300,
        rrf_offset=60,
        query_tokens=128,
        passage_tokens=512,
        pair_tokens=384,
        batch_size=64,
        encoder_sha256="1" * 64,
        reranker_sha256="2" * 64,
        encoder_checkpoint="encoder",
        reranker_checkpoint="reranker",
    )

    class WrongWeights:
        def __init__(self, *args, **kwargs):
            self.weights_sha256 = "0" * 64

    monkeypatch.setattr(pe, "PortableE5", WrongWeights)
    monkeypatch.setattr(pr, "PortableCrossEncoder", WrongWeights)
    with pytest.raises(ValueError, match="R2b checkpoint checksum"):
        _Encoder(None, "cuda", deployment)
    with pytest.raises(ValueError, match="R3 checkpoint checksum"):
        _Reranker(None, "cuda", deployment)


def test_frozen_loader_rejects_wrong_dataset_before_model_loading(tmp_path, monkeypatch):
    import temporalproof.service.loader as loader

    archive = tmp_path / "archive"
    split = tmp_path / "split"
    archive.write_text("wrong corpus")
    split.write_text("wrong split")
    settings = ServiceSettings(
        archive=archive,
        split=split,
        db_url=None,
        pipeline_manifest="configs/experiments/nc12_service_pipeline.json",
    )
    monkeypatch.setattr(loader, "lexical_factory", lambda: pytest.fail("must fail before loading"))
    with pytest.raises(ValueError, match="dataset/split mismatch"):
        loader.load_engine(settings)
