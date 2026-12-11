import hashlib

import psycopg
import pytest

from app.config import settings
from app.db import apply_schema, connect

TEST_DB = "clausedesk_test"


class FakeEmbedder:
    """Deterministic vectors, no network. Counts what it was asked to embed."""

    def __init__(self, model="fake-embedding"):
        self.model = model
        self.calls = 0
        self.texts: list[str] = []

    def embed(self, texts):
        self.calls += 1
        self.texts.extend(texts)
        return [
            [byte / 255 for byte in hashlib.sha256(text.encode()).digest()] * 48
            for text in texts
        ]


@pytest.fixture
def test_database(monkeypatch):
    """A separate, emptied database, so tests never touch your real data."""
    server, _, _ = settings.database_url.rpartition("/")
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        if not conn.execute(
            "SELECT 1 FROM pg_database WHERE datname = %s", (TEST_DB,)
        ).fetchone():
            conn.execute(f"CREATE DATABASE {TEST_DB}")
    monkeypatch.setattr(settings, "database_url", f"{server}/{TEST_DB}")
    apply_schema()
    with connect() as conn:
        conn.execute("TRUNCATE documents, chunks, embedding_cache RESTART IDENTITY CASCADE")


@pytest.fixture
def conn(test_database):
    with connect() as connection:
        connection.autocommit = True
        yield connection


@pytest.fixture
def embedder():
    return FakeEmbedder()
