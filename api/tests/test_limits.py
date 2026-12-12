"""The login limit and the daily spend cap."""

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app import limits
from app.config import settings
from app.limits import LoginLimiter, record_spend
from app.main import app
from app.sse import Models, get_models
from test_review import CONTRACT_DIR, ClauseAwareReranker, FakeChat


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_five_wrong_passwords_block_that_client_until_they_age_out():
    clock = Clock()
    limiter = LoginLimiter(clock)
    for _ in range(5):
        assert not limiter.blocked("1.2.3.4")
        limiter.record_failure("1.2.3.4")
    assert limiter.blocked("1.2.3.4")
    assert not limiter.blocked("5.6.7.8")  # somebody else is unaffected
    clock.now += limits.WINDOW_SECONDS + 1
    assert not limiter.blocked("1.2.3.4")


def test_many_clients_together_trip_the_overall_brake():
    limiter = LoginLimiter(Clock())
    for number in range(limits.MAX_FAILURES_OVERALL):
        limiter.record_failure(f"10.0.0.{number}")  # each address fails only once
    assert limiter.blocked("203.0.113.9")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(settings, "session_secret", SecretStr("s" * 40))
    monkeypatch.setattr(settings, "demo_password", SecretStr("right-password"))
    return TestClient(app)


def log_in(client, password, **kwargs):
    return client.post("/api/login", json={"username": "lee", "password": password}, **kwargs)


def test_login_is_refused_after_five_wrong_passwords_even_with_the_right_one(client):
    assert [log_in(client, "wrong").status_code for _ in range(5)] == [401] * 5
    assert log_in(client, "wrong").status_code == 429
    assert log_in(client, "right-password").status_code == 429


def test_a_correct_login_is_not_counted(client):
    for _ in range(10):
        assert log_in(client, "right-password").status_code == 200


def test_the_forwarded_address_is_only_believed_behind_our_own_proxy(client, monkeypatch):
    for number in range(5):
        log_in(client, "wrong", headers={"X-Forwarded-For": f"9.9.9.{number}"})
    # Not trusted: all five were counted against the one real address.
    assert log_in(client, "right-password", headers={"X-Forwarded-For": "8.8.8.8"}).status_code == 429

    limits.login_limiter.reset()
    monkeypatch.setattr(settings, "trust_proxy", True)
    for _ in range(5):
        log_in(client, "wrong", headers={"X-Forwarded-For": "9.9.9.9"})
    assert log_in(client, "right-password", headers={"X-Forwarded-For": "9.9.9.9"}).status_code == 429
    assert log_in(client, "right-password", headers={"X-Forwarded-For": "8.8.8.8"}).status_code == 200


# --- the spend cap ----------------------------------------------------------------


@pytest.fixture
def api(conn, embedder, monkeypatch):
    monkeypatch.setattr(settings, "session_secret", SecretStr("s" * 40))
    monkeypatch.setattr(settings, "demo_password", SecretStr("test-password"))
    app.dependency_overrides[get_models] = lambda: Models(FakeChat(), embedder, ClauseAwareReranker())
    client = TestClient(app)
    token = client.post("/api/login", json={"username": "lee", "password": "test-password"}).json()["token"]
    yield client, {"Authorization": f"Bearer {token}"}
    app.dependency_overrides.clear()


def test_spend_is_added_up_over_the_last_day_only(conn):
    record_spend(conn, "lee", "ask", 0.25)
    record_spend(conn, "lee", "review", 0.5)
    record_spend(conn, "lee", "ask", 0)  # free (a cache hit): nothing is written
    conn.execute("INSERT INTO usage_log (at, user_id, kind, cost_usd) VALUES (now() - interval '2 days', 'x', 'ask', 99)")
    assert limits.spent_last_day(conn) == pytest.approx(0.75)


def test_new_model_work_is_refused_once_the_budget_is_used(api, conn, embedder, monkeypatch):
    client, headers = api
    monkeypatch.setattr(settings, "daily_budget_usd", 1.0)
    record_spend(conn, "priya", "ask", 1.0)

    assert client.post("/api/ask", json={"question": "hello"}, headers=headers).status_code == 429
    from app.ingest.upload import ingest_upload

    document_id = ingest_upload(conn, "c.txt", (CONTRACT_DIR / "01-clean.txt").read_bytes(), embedder)
    assert client.post("/api/reviews", json={"document_id": document_id}, headers=headers).status_code == 429
    assert client.post("/api/reviews/batch", json={"document_ids": [document_id]}, headers=headers).status_code == 429
    # Looking at what exists is still fine.
    assert client.get("/api/reviews", headers=headers).status_code == 200


def test_a_review_counts_toward_the_budget(api, conn, embedder, monkeypatch):
    client, headers = api
    from app.ingest.upload import ingest_upload

    document_id = ingest_upload(conn, "c.txt", (CONTRACT_DIR / "04-low-liability-cap.txt").read_bytes(), embedder)
    assert client.post("/api/reviews", json={"document_id": document_id}, headers=headers).status_code == 202
    assert limits.spent_last_day(conn) > 0


def test_a_budget_of_zero_means_no_limit(api, conn, monkeypatch):
    monkeypatch.setattr(settings, "daily_budget_usd", 0)
    record_spend(conn, "priya", "ask", 1000)
    assert not limits.over_budget(conn)
