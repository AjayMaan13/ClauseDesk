"""Needs the database: docker compose up -d db"""

from fastapi.testclient import TestClient

from app.config import settings
from app.db import apply_schema, connect
from app.main import app


def test_health_ok():
    with TestClient(app) as client:  # runs startup, which applies the schema
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"ok": True}


def test_health_fails_without_database(monkeypatch):
    monkeypatch.setattr(settings, "database_url", "postgresql://x@127.0.0.1:1/none")
    response = TestClient(app).get("/health")  # no startup, so only the check runs
    assert response.status_code == 503
    assert response.json() == {"ok": False}


def test_schema_is_repeatable_and_complete():
    apply_schema()
    apply_schema()
    with connect() as conn:
        rows = conn.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'public'"
        ).fetchall()
    assert {"documents", "chunks", "embedding_cache"} <= {name for (name,) in rows}
