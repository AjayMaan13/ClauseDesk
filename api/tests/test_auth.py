from datetime import UTC, datetime, timedelta
from pathlib import Path

import jwt
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.config import settings
from app.ingest.pipeline import ingest_path
from app.main import app

SECRET = "test-secret-that-is-long-enough-0123456789"
PASSWORD = "test-password"
POLICIES = Path(__file__).parents[2] / "data" / "policies"


@pytest.fixture(autouse=True)
def configured(monkeypatch):
    monkeypatch.setattr(settings, "session_secret", SecretStr(SECRET))
    monkeypatch.setattr(settings, "demo_password", SecretStr(PASSWORD))


@pytest.fixture
def client():
    return TestClient(app)


def log_in(client, username, password=PASSWORD):
    return client.post("/api/login", json={"username": username, "password": password})


def headers(token):
    return {"Authorization": f"Bearer {token}"}


def test_login_returns_the_users_role(client):
    assert log_in(client, "priya").json()["role"] == "procurement"


@pytest.mark.parametrize("username, password", [("priya", "wrong"), ("nobody", PASSWORD)])
def test_wrong_credentials(client, username, password):
    assert log_in(client, username, password).status_code == 401


@pytest.mark.parametrize("name", ["session_secret", "demo_password"])
def test_unconfigured_login_is_refused(client, monkeypatch, name):
    monkeypatch.setattr(settings, name, SecretStr(""))
    assert log_in(client, "priya", "").status_code == 503


def token(secret=SECRET, sub="harper", minutes=5, algorithm="HS256"):
    claims = {"sub": sub, "role": "hr", "exp": datetime.now(UTC) + timedelta(minutes=minutes)}
    return jwt.encode(claims, secret, algorithm=algorithm)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        "rubbish",
        token(secret="another-secret-that-is-long-enough-000"),
        token(minutes=-1),
        token(sub="mallory"),
        token(secret=None, algorithm="none"),
    ],
    ids=["none", "rubbish", "wrong key", "expired", "unknown user", "unsigned"],
)
def test_bad_tokens_are_refused(client, bad):
    assert client.get("/api/chunks/1", headers=headers(bad) if bad else {}).status_code == 401


def test_role_in_a_token_cannot_override_the_user_table(client, conn, embedder):
    ingest_path(conn, POLICIES, embedder)
    (chunk_id,) = conn.execute(
        "SELECT c.id FROM chunks c JOIN documents d ON d.id = c.document_id"
        " WHERE d.source_path = 'policies/compensation-guidelines.md' LIMIT 1"
    ).fetchone()
    url = f"/api/chunks/{chunk_id}"
    # token() claims role "hr", but priya is procurement
    assert client.get(url, headers=headers(token(sub="priya"))).status_code == 404
    hr = log_in(client, "harper").json()["token"]
    assert client.get(url, headers=headers(hr)).json()["title"] == "Compensation Guidelines"


@pytest.mark.parametrize("chunk_id, status", [("0", 422), (str(2**63), 422), ("999999", 404)])
def test_chunk_id_limits(client, test_database, chunk_id, status):
    response = client.get(f"/api/chunks/{chunk_id}", headers=headers(token()))
    assert response.status_code == status
