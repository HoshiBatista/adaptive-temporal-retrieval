"""Exercise the built wheel's API/migrations away from the checkout, without models/data."""

import argparse
import os
import sys
import tempfile
import zipfile
from datetime import date
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    args = parser.parse_args()
    wheel = args.wheel.resolve()
    with tempfile.TemporaryDirectory(prefix="temporalproof-wheel-") as temporary:
        root = Path(temporary)
        with zipfile.ZipFile(wheel) as archive:
            if any(name.startswith("/") or ".." in Path(name).parts for name in archive.namelist()):
                raise ValueError("unsafe wheel member")
            archive.extractall(root)
        sys.path.insert(0, str(root))
        previous = Path.cwd()
        os.chdir(root)
        try:
            from fastapi.testclient import TestClient

            import temporalproof
            from temporalproof.service.api import create_app
            from temporalproof.service.engine import SearchEngine
            from temporalproof.service.settings import ServiceSettings

            if not Path(temporalproof.__file__).is_relative_to(root):
                raise RuntimeError("imported checkout instead of built wheel")
            settings = ServiceSettings(
                results_dir=root / "no-research-inputs",
                db_url=f"sqlite:///{root / 'synthetic.sqlite3'}",
            )
            engine = SearchEngine({}, encoder=None, reranker=None)
            app = create_app(
                lambda _: engine, settings, background=False, today=lambda: date(2026, 1, 1)
            )
            with TestClient(app) as client:
                assert client.get("/api/health").json()["status"] == "ready"
                assert client.get("/openapi.json").status_code == 200
                assert client.get("/api/research").status_code == 200
                created = client.post(
                    "/api/kb/documents",
                    json={
                        "title": "Synthetic leave rule",
                        "text": "Leave allowance is 15 days.",
                        "valid_from": "2020-01-01",
                    },
                )
                assert created.status_code == 201, created.text
                old = created.json()
                document_id = old["document"]["id"]
                detail = client.get(f"/api/kb/documents/{document_id}").json()
                passage_id = detail["versions"][0]["passages"][0]["id"]
                saved = client.post(
                    "/api/kb/answers",
                    json={
                        "question": "Current leave?",
                        "passage_ids": [passage_id],
                        "as_of": None,
                    },
                )
                assert saved.status_code == 201, saved.text
                revised = client.post(
                    f"/api/kb/documents/{document_id}/versions",
                    json={
                        "text": "Leave allowance is 20 days.",
                        "valid_from": "2022-01-01",
                    },
                )
                assert revised.status_code == 201, revised.text
                assert revised.json()["change_impact"]
                status = client.get(f"/api/kb/answers/{saved.json()['id']}").json()
                assert status["status"] == "review_required"
                for as_of, expected in (("2021-01-01", "15"), ("2023-01-01", "20")):
                    response = client.post(
                        "/api/kb/search", json={"query": "leave", "as_of": as_of}
                    )
                    assert response.status_code == 200, response.text
                    assert any(expected in hit["text"] for hit in response.json()["hits"])
                invalid = client.post("/api/search", json={"query": "", "domain": "missing"})
                assert invalid.status_code == 422 and invalid.json()["error"]["request_id"]
            print(
                "Built-wheel smoke passed: health/OpenAPI, migrations, revisions, history, "
                "review_required, validation errors; no models/data"
            )
        finally:
            os.chdir(previous)


if __name__ == "__main__":
    main()
