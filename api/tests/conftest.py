import hashlib
import os

import pytest

from app.config import settings
from app.db import apply_schema, connect, ensure_database
from app.review.graph import setup_checkpointer

TEST_DB = os.environ.get("CLAUSEDESK_TEST_DB", "clausedesk_test")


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
    monkeypatch.setattr(settings, "database_url", ensure_database(TEST_DB))
    apply_schema()
    setup_checkpointer()  # the tables that hold paused reviews
    with connect() as conn:
        conn.execute(
            "TRUNCATE documents, chunks, embedding_cache, audit_events, answer_cache, batch_jobs, usage_log"
            " RESTART IDENTITY CASCADE"
        )  # reviews, findings and approvals go with documents
        conn.execute("TRUNCATE checkpoints, checkpoint_blobs, checkpoint_writes")


@pytest.fixture
def conn(test_database):
    with connect() as connection:
        connection.autocommit = True
        yield connection


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture(autouse=True)
def fresh_login_limit():
    """Wrong-password counts must not leak from one test into the next."""
    from app.limits import login_limiter

    login_limiter.reset()
