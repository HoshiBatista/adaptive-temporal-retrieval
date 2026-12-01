from datetime import date

import numpy as np
import pytest

pytest.importorskip("fastapi")
from alembic.autogenerate import compare_metadata  # noqa: E402
from alembic.migration import MigrationContext  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from service_fakes import make_engine  # noqa: E402
from sqlalchemy import inspect  # noqa: E402

from temporalproof.service.api import create_app  # noqa: E402
from temporalproof.service.kb.chunking import sha256_text, split_passages  # noqa: E402
from temporalproof.service.kb.db import downgrade, upgrade  # noqa: E402
from temporalproof.service.kb.db import make_engine as make_db
from temporalproof.service.kb.models import Base  # noqa: E402
from temporalproof.service.settings import ServiceSettings  # noqa: E402

TODAY = date(2024, 3, 1)
LEAVE = (
    "Annual leave policy. Employees accrue paid leave each calendar year, and unused days "
    "may be carried over to the next year with the approval of a line manager."
)
V1_DAYS = (
    "Each employee receives 15 days of annual leave per year. Part-time employees receive "
    "a proportional number of days based on their contracted hours."
)
V2_DAYS = V1_DAYS.replace("15 days", "18 days")
TRAVEL = (
    "Travel expenses are reimbursed within 30 days of submission. Receipts must be attached "
    "to every claim, and claims older than ninety days are not accepted."
)


def text(days: str) -> str:
    return f"{LEAVE}\n\n{days}\n\n{TRAVEL}"


@pytest.fixture
def client(tmp_path):
    settings = ServiceSettings(results_dir=tmp_path, db_url=f"sqlite:///{tmp_path}/kb.sqlite3")
    app = create_app(lambda p: make_engine(), settings, background=False, today=lambda: TODAY)
    with TestClient(app) as test_client:
        yield test_client


def passage_with(document: dict, version_number: int, needle: str) -> int:
    version = next(v for v in document["versions"] if v["number"] == version_number)
    return next(p["id"] for p in version["passages"] if needle in p["text"])


def test_passages_are_deterministic_and_unchanged_paragraphs_keep_their_hash():
    a, b = split_passages(text(V1_DAYS), min_chars=10), split_passages(text(V2_DAYS), min_chars=10)
    assert len(a) == len(b) == 3 and a == split_passages(text(V1_DAYS), min_chars=10)
    assert [sha256_text(x) == sha256_text(y) for x, y in zip(a, b, strict=True)] == [
        True,
        False,
        True,
    ]
    long = split_passages("Sentence one is here. " * 100, max_chars=300, min_chars=50)
    assert all(len(p) <= 300 for p in long) and len(long) > 1


def test_migration_matches_models_and_downgrades_cleanly():
    engine = make_db("sqlite:///:memory:")
    upgrade(engine)
    with engine.connect() as connection:
        assert compare_metadata(MigrationContext.configure(connection), Base.metadata) == []
    downgrade(engine)
    assert inspect(engine).get_table_names() == ["alembic_version"]


def test_two_revisions_as_of_search_and_conservative_change_impact(client):
    """ROADMAP M5 acceptance: ingest two revisions → search as of each date → distinct
    cited evidence; ChangeImpact flags only present-day answers whose cited text changed."""
    created = client.post(
        "/api/kb/documents",
        json={"title": "Leave policy", "text": text(V1_DAYS), "valid_from": "2021-01-01"},
    )
    assert created.status_code == 201
    doc_id = created.json()["document"]["id"]
    doc = client.get(f"/api/kb/documents/{doc_id}").json()
    days_v1, travel_v1 = passage_with(doc, 1, "15 days"), passage_with(doc, 1, "Travel")

    def save(as_of, passages):
        body = {"question": "How many leave days?", "as_of": as_of, "passage_ids": passages}
        response = client.post("/api/kb/answers", json=body)
        assert response.status_code == 201 and response.json()["status"] == "ok"
        return response.json()["id"]

    current = save(None, [days_v1])
    historical = save("2021-06-01", [days_v1])
    unaffected = save(None, [travel_v1])

    added = client.post(
        f"/api/kb/documents/{doc_id}/versions",
        json={"text": text(V2_DAYS), "valid_from": "2022-06-01", "note": "leave increased"},
    )
    assert added.status_code == 201
    (event,) = added.json()["change_impact"]
    assert event["answer_id"] == current and event["changed_passage_ids"] == [days_v1]
    versions = added.json()["document"]["versions"]
    assert [v["effective_until"] for v in versions] == ["2022-06-01", None]
    assert [v["status_today"] for v in versions] == ["expired", "valid"]

    def top(as_of):
        body = {"query": "how many days of annual leave", "as_of": as_of, "k": 1}
        (hit,) = client.post("/api/kb/search", json=body).json()["hits"]
        return hit

    old, new = top("2021-06-01"), top("2023-01-01")
    assert "15 days" in old["text"] and old["version_number"] == 1 and old["status"] == "valid"
    assert "18 days" in new["text"] and new["version_number"] == 2
    assert old["passage_id"] != new["passage_id"]
    assert top("2022-05-31")["version_number"] == 1 and top("2022-06-01")["version_number"] == 2
    assert (
        client.post("/api/kb/search", json={"query": "leave", "as_of": "2020-01-01"}).json()["hits"]
        == []
    )

    statuses = {a["id"]: a["status"] for a in client.get("/api/kb/answers").json()}
    assert statuses == {current: "review_required", historical: "ok", unaffected: "ok"}
    detail = client.get(f"/api/kb/answers/{current}").json()
    assert detail["citations"][0]["changed_since"] is True
    reviewed = client.post(f"/api/kb/answers/{current}/review").json()
    assert reviewed["status"] == "ok" and reviewed["events"][0]["status"] == "reviewed"


def test_unknown_applicability_is_labelled_not_assumed(client):
    client.post(
        "/api/kb/documents", json={"title": "Undated memo", "text": "Remote work is allowed."}
    )
    body = {"query": "remote work", "as_of": "2023-01-01"}
    (hit,) = client.post("/api/kb/search", json=body).json()["hits"]
    assert hit["status"] == "unknown" and hit["valid_from"] is None
    body["include_unknown"] = False
    assert client.post("/api/kb/search", json=body).json()["hits"] == []


@pytest.mark.parametrize(
    "payload",
    [
        {"title": "x", "text": "   "},
        {"title": "", "text": "a"},
        {"title": "x", "text": "a", "valid_from": "2022-01-01", "valid_until": "2021-01-01"},
        {"title": "x", "text": "a", "unexpected": 1},
    ],
)
def test_document_validation(client, payload):
    response = client.post("/api/kb/documents", json=payload)
    assert response.status_code == 422 and response.json()["error"]["code"] == "invalid_request"


def test_conflicts_and_missing_references(client):
    doc = client.post(
        "/api/kb/documents", json={"title": "P", "text": "a b", "valid_from": "2021-01-01"}
    ).json()["document"]
    same_day = client.post(
        f"/api/kb/documents/{doc['id']}/versions", json={"text": "c d", "valid_from": "2021-01-01"}
    )
    assert same_day.status_code == 409 and same_day.json()["error"]["code"] == "conflict"
    assert client.post("/api/kb/documents/999/versions", json={"text": "x"}).status_code == 404
    assert client.get("/api/kb/answers/5").status_code == 404
    missing = client.post("/api/kb/answers", json={"question": "q", "passage_ids": [999]})
    assert missing.status_code == 404
    duplicate = client.post("/api/kb/answers", json={"question": "q", "passage_ids": [1, 1]})
    assert duplicate.status_code == 422


def test_hybrid_retrieval_when_the_engine_has_an_encoder(tmp_path):
    class Encoder:
        def encode_query(self, text):
            return np.ones(4) / 2

        def encode_passages(self, texts):
            return np.stack([np.ones(4) / 2 for _ in texts])

    engine = make_engine()
    engine.encoder = Encoder()
    settings = ServiceSettings(results_dir=tmp_path, db_url=f"sqlite:///{tmp_path}/kb.sqlite3")
    app = create_app(lambda p: engine, settings, background=False, today=lambda: TODAY)
    with TestClient(app) as client:
        client.post(
            "/api/kb/documents", json={"title": "T", "text": TRAVEL, "valid_from": "2020-01-01"}
        )
        out = client.post("/api/kb/search", json={"query": "travel expenses"}).json()
    assert out["retrieval"] == "hybrid" and out["as_of"] == "2024-03-01" and len(out["hits"]) == 1
