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


def test_model_health_follows_the_model_service(monkeypatch):
    from app import main
    from app.sse import Models, get_models

    class Embedder:
        def __init__(self, fails):
            self.fails, self.calls = fails, 0

        def embed(self, texts):
            self.calls += 1
            if self.fails:
                raise RuntimeError("HTTP 401: User not found.")
            return [[0.0]]

    client = TestClient(main.app)
    try:
        for fails, expected in ((True, 503), (False, 200)):
            main._model_check.update(at=0.0, ok=False)  # forget the remembered answer
            embedder = Embedder(fails)
            main.app.dependency_overrides[get_models] = lambda: Models(None, embedder, None)
            assert client.get("/health/model").status_code == expected
            client.get("/health/model")
            assert embedder.calls == 1  # the second call used the remembered answer
    finally:
        main.app.dependency_overrides.clear()
