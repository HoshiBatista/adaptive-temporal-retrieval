import json
import threading

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402
from service_fakes import make_engine  # noqa: E402

from temporalproof.service.api import create_app  # noqa: E402
from temporalproof.service.settings import ServiceSettings  # noqa: E402


@pytest.fixture
def client(tmp_path):
    settings = ServiceSettings(results_dir=tmp_path, db_url=None)
    app = create_app(lambda progress: make_engine(), settings, background=False)
    with TestClient(app) as test_client:
        yield test_client


def test_health_reports_ready_and_models(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ready" and body["models"] == {"lexical": "fake"}


def test_domains_list_methods(client):
    (domain,) = client.get("/api/domains").json()
    assert domain["name"] == "company_policies" and domain["passages"] == 6
    assert domain["methods"] == ["lexical", "fast", "var_ce", "global_fused", "full_ce"]


def test_examples_exclude_training_queries(client):
    examples = client.get("/api/domains/company_policies/examples").json()
    assert [e["query_id"] for e in examples] == [10]
    assert examples[0]["partition"] == "validation"


def test_search_contract(client):
    response = client.post(
        "/api/search",
        json={
            "query": " 2022년 6월 연차 일수 ",
            "domain": "company_policies",
            "methods": ["fast", "var_ce"],
            "k": 3,
            "query_id": 10,
        },
    )
    assert response.status_code == 200
    assert "lexical;dur=" in response.headers["server-timing"]
    assert len(response.headers["x-request-id"]) == 32
    body = response.json()
    assert body["query"] == "2022년 6월 연차 일수"
    assert [r["method"] for r in body["results"]] == ["fast", "var_ce"]
    assert all(len(r["items"]) == 3 for r in body["results"])
    assert body["gold"] == [2] and "ndcg_at_10" in body["results"][0]["metrics"]
    assert body["ce_pairs"] == 3
    shown = {i["doc_id"] for r in body["results"] for i in r["items"]}
    assert shown <= {int(k) for k in body["passages"]}
    family = body["families"][0]
    assert family["scored"] and set(family["members"]) == {1, 2, 3}


@pytest.mark.parametrize(
    "payload, field",
    [
        ({"query": "   ", "domain": "company_policies"}, "query"),
        ({"query": "x" * 501, "domain": "company_policies"}, "query"),
        ({"query": "a", "domain": "company_policies", "methods": ["magic"]}, "methods"),
        ({"query": "a", "domain": "company_policies", "methods": ["fast", "fast"]}, "methods"),
        ({"query": "a", "domain": "company_policies", "k": 0}, "k"),
        ({"query": "a", "domain": "company_policies", "extra": 1}, "extra"),
    ],
)
def test_invalid_requests_share_the_error_shape(client, payload, field):
    response = client.post("/api/search", json=payload, headers={"X-Request-ID": "abc"})
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "invalid_request" and error["request_id"] == "abc"
    assert any(field in d["loc"] for d in error["details"])


def test_not_found_errors(client):
    unknown_domain = client.post("/api/search", json={"query": "a", "domain": "nope"})
    assert unknown_domain.status_code == 404
    assert unknown_domain.json()["error"]["code"] == "not_found"
    test_query = client.post(
        "/api/search", json={"query": "a", "domain": "company_policies", "query_id": 999}
    )
    assert test_query.status_code == 404
    assert client.get("/api/domains/company_policies/passages/77").status_code == 404
    assert client.get("/api/domains/company_policies/passages/2").json()["doc_id"] == 2


def test_unavailable_method_is_rejected(tmp_path):
    settings = ServiceSettings(db_url=None)
    app = create_app(lambda p: make_engine(rerank=False), settings, background=False)
    with TestClient(app) as client:
        response = client.post(
            "/api/search", json={"query": "a", "domain": "company_policies", "methods": ["var_ce"]}
        )
    assert response.status_code == 422 and "unavailable" in response.json()["error"]["message"]


def test_loading_and_failed_engine_return_503():
    gate = threading.Event()

    def slow(progress):
        progress("encoding corpus")
        gate.wait(5)
        return make_engine()

    with TestClient(create_app(slow, ServiceSettings(db_url=None))) as client:
        health = client.get("/api/health").json()
        assert health["status"] == "loading"
        response = client.post("/api/search", json={"query": "a", "domain": "company_policies"})
        assert response.status_code == 503 and response.json()["error"]["code"] == "not_ready"
        gate.set()

    def broken(progress):
        raise FileNotFoundError("datasets.zip")

    with TestClient(create_app(broken, ServiceSettings(db_url=None), background=False)) as client:
        health = client.get("/api/health").json()
        assert health["status"] == "failed" and "datasets.zip" in health["stage"]


def test_research_summary_reads_committed_aggregates(tmp_path):
    app = create_app(lambda p: make_engine(), ServiceSettings(db_url=None), background=False)
    with TestClient(app) as client:
        body = client.get("/api/research").json()
    by_key = {m["key"]: m for m in body["metrics"]}
    assert round(by_key["r2b_delta"]["value"], 4) == 0.1479
    assert body["latency_ms"]["fast"]["p50_ms"] > 0
    assert set(body["transfer"]) == {"university", "terms_of_service", "law"}
    settings = ServiceSettings(results_dir=tmp_path, db_url=None)
    empty = create_app(lambda p: make_engine(), settings, background=False)
    with TestClient(empty) as client:
        metrics = client.get("/api/research").json()["metrics"]
    assert all(m["value"] is None for m in metrics)
    json.dumps(metrics)


def test_settings_from_environment():
    settings = ServiceSettings.from_env(
        {"TP_DOMAINS": "company_policies, law", "TP_R3_RUN": "none", "TP_DEVICE": "cpu"}
    )
    assert settings.domains == ("company_policies", "law") and settings.r3_run is None
    with pytest.raises(ValueError):
        ServiceSettings.from_env({"TP_DOMAINS": "mars"})
