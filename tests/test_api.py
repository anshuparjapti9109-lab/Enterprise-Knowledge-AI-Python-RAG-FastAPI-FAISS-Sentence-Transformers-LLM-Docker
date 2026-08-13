"""
Integration tests for the FastAPI application.

Uses `TestClient` against a fresh app instance pointed at an isolated
temporary data directory, with the offline "mock" LLM provider, so the
full upload -> index -> query -> delete lifecycle can be exercised without
any external network calls.
"""
from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "data" / "uploads"))
    monkeypatch.setenv("INDEX_DIR", str(tmp_path / "data" / "index"))
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "data" / "cache"))
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "data" / "logs"))
    monkeypatch.setenv("EVAL_REPORT_DIR", str(tmp_path / "data" / "eval_reports"))
    monkeypatch.setenv("LLM_PROVIDER", "mock")

    # Import after env vars are set so `get_settings()` (an lru_cache
    # singleton) picks up the isolated test paths.
    from app.utils.config import get_settings

    get_settings.cache_clear()

    from app.main import create_app

    app = create_app()
    with TestClient(app) as test_client:
        yield test_client

    get_settings.cache_clear()


def test_health_endpoint(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["llm_provider"] == "mock"


def test_query_without_documents_returns_400(client):
    response = client.post("/api/v1/query", json={"question": "What is the leave policy?"})
    assert response.status_code == 400


def test_upload_rejects_non_pdf(client):
    response = client.post(
        "/api/v1/upload",
        files={"file": ("notes.txt", b"just some text", "text/plain")},
    )
    assert response.status_code == 400


def test_full_lifecycle_upload_query_delete(client, sample_pdf_path):
    with open(sample_pdf_path, "rb") as f:
        upload_response = client.post(
            "/api/v1/upload",
            files={"file": ("handbook.pdf", f, "application/pdf")},
        )
    assert upload_response.status_code == 201
    upload_body = upload_response.json()
    document_id = upload_body["document_id"]
    assert upload_body["num_pages"] == 2

    docs_response = client.get("/api/v1/documents")
    assert docs_response.status_code == 200
    assert docs_response.json()["total"] == 1

    query_response = client.post(
        "/api/v1/query",
        json={"question": "How many remote work days are employees allowed?"},
    )
    assert query_response.status_code == 200
    query_body = query_response.json()
    assert "answer" in query_body
    assert isinstance(query_body["sources"], list)

    metrics_response = client.get("/api/v1/metrics")
    assert metrics_response.status_code == 200
    assert metrics_response.json()["total_queries"] >= 1

    delete_response = client.delete(f"/api/v1/document/{document_id}")
    assert delete_response.status_code == 200
    assert delete_response.json()["deleted"] is True

    delete_again_response = client.delete(f"/api/v1/document/{document_id}")
    assert delete_again_response.status_code == 404
