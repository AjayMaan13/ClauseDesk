"""Tests for bulk review through the batch service. No network.

FakeBatch plays OpenRouter's batch service: it keeps the requests it is sent and,
when told the batch is done, answers each one the way the fake review model does
(and can fail, garble or drop chosen answers).
"""

import json

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.batch import jobs
from app.config import settings
from app.ingest.upload import ingest_upload
from app.main import app
from app.review import service, store
from app.review.schemas import Decision
from app.sse import Models, get_models
from test_review import (
    CONTRACT_DIR,
    EXPECTED,
    ClauseAwareReranker,
    FakeChat,
)


class FakeBatch:
    model = "fake-chat"

    def __init__(self, fail=(), garble=(), drop=()):
        self.requests: list[dict] = []
        self.state = "in_progress"  # what status() reports
        self.fail, self.garble, self.drop = set(fail), set(garble), set(drop)  # custom_ids

    def request_body(self, messages, tools, tool_choice):
        return {"messages": messages, "tools": tools, "tool_choice": tool_choice}

    def submit(self, requests):
        self.requests = requests
        return "batch-1"

    def status(self, batch_id):
        return {"status": self.state, "error": None, "usage": {"cost": 0.01}}

    def results(self, batch_id):
        judge = FakeChat().judge
        rows = []
        for request in self.requests:
            custom_id = request["custom_id"]
            if custom_id in self.drop:
                continue
            if custom_id in self.fail:
                rows.append({"custom_id": custom_id, "response": None, "error": {"message": "overloaded"}})
                continue
            answer = {"verdict": "banana"} if custom_id in self.garble else judge(
                request["body"]["messages"][-1]["content"]
            )
            call = {"id": "t", "type": "function",
                    "function": {"name": "report_finding", "arguments": json.dumps(answer)}}
            rows.append({
                "custom_id": custom_id,
                "error": None,
                "response": {"body": {"choices": [{"message": {"tool_calls": [call]}}],
                                      "usage": {"total_tokens": 100}}},
            })
        return rows


@pytest.fixture
def batched(conn, embedder):
    """batched("01-clean", "04-low-liability-cap") uploads synthetic contracts and sends them as
    one batch. Returns (job id, review ids, the fake batch, the chat used for drafts)."""

    def start(*names, batch=None, synthetic=True):
        batch, chat = batch or FakeBatch(), FakeChat()
        ids = [
            ingest_upload(conn, f"{n}.txt", (CONTRACT_DIR / f"{n}.txt").read_bytes(), embedder, synthetic)
            for n in names
        ]
        job_id, review_ids = jobs.prepare(conn, ids, "legal", "lee", chat)
        jobs.submit(conn, job_id, batch, chat, embedder, ClauseAwareReranker())
        return job_id, review_ids, batch, chat

    return start


def refresh(conn, embedder, job_id, batch, chat):
    return jobs.refresh(conn, job_id, batch, chat, embedder, ClauseAwareReranker())


def flagged(conn, review_id):
    review = store.get_review(conn, review_id, "legal")
    return sorted(f["rule_id"] for f in review["findings"] if f["flagged"])


# --- the happy path -------------------------------------------------------------------


def test_finished_batch_reviews_wait_in_the_approval_queue(conn, embedder, batched):
    names = ["01-clean", "04-low-liability-cap", "12-many-problems"]
    job_id, review_ids, batch, chat = batched(*names)
    assert all(store.get_review(conn, r, "legal")["status"] == "processing" for r in review_ids)

    batch.state = "completed"
    assert refresh(conn, embedder, job_id, batch, chat) == "finished"

    for name, review_id in zip(names, review_ids):
        review = store.get_review(conn, review_id, "legal")
        assert review["status"] == "awaiting_approval"  # nobody has decided anything
        assert flagged(conn, review_id) == sorted(EXPECTED[name])
    assert conn.execute("SELECT count(*) FROM approvals").fetchone()[0] == 0
    # The batch answered every rule question; the chat only wrote the two drafts.
    assert [m[0]["content"][:20] for m in chat.requests if "Problems found" in m[1]["content"]]
    assert not any("RULE" in m[-1]["content"] for m in chat.requests)

    actions = [a["action"] for a in store.list_audit(conn)]
    assert "batch_submitted" in actions and "batch_finished" in actions


def test_one_question_per_rule_with_a_matching_clause(conn, embedder, batched):
    job_id, review_ids, batch, _ = batched("09-missing-clauses")
    ids = [r["custom_id"] for r in batch.requests]
    assert ids == sorted(set(ids))  # unique
    assert all(i.startswith(f"review-{review_ids[0]}-") for i in ids)
    assert all(set(i) <= set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") for i in ids)
    assert len(ids) < 10  # rules whose clause is missing are not sent to the model


def test_an_approved_batch_review_is_recorded_like_any_other(conn, embedder, batched):
    job_id, review_ids, batch, chat = batched("04-low-liability-cap")
    batch.state = "completed"
    refresh(conn, embedder, job_id, batch, chat)
    service.decide_review(
        conn, review_ids[0], "legal", Decision(decision="approve", user="lee"),
        chat, embedder, ClauseAwareReranker(),
    )
    assert store.get_review(conn, review_ids[0], "legal")["status"] == "approved"


def test_instructions_inside_a_batched_contract_change_nothing(conn, embedder, batched):
    job_id, review_ids, batch, chat = batched("11-injection")
    batch.state = "completed"
    refresh(conn, embedder, job_id, batch, chat)
    assert store.get_review(conn, review_ids[0], "legal")["status"] == "awaiting_approval"


# --- failures ---------------------------------------------------------------------------


def test_a_partial_failure_asks_again_only_for_the_failed_questions(conn, embedder, batched):
    job_id, review_ids, batch, chat = batched("12-many-problems")
    ids = [r["custom_id"] for r in batch.requests]
    batch.fail, batch.garble, batch.drop = {ids[0]}, {ids[1]}, {ids[2]}  # three kinds of failure
    batch.state = "completed"

    assert refresh(conn, embedder, job_id, batch, chat) == "finished"
    asked_again = [m for m in chat.requests if "RULE" in m[-1]["content"]]
    assert len(asked_again) == 3  # exactly the three, nothing else
    retried = conn.execute("SELECT custom_id FROM batch_requests WHERE retried ORDER BY custom_id").fetchall()
    assert [r[0] for r in retried] == sorted(ids[:3])
    assert flagged(conn, review_ids[0]) == sorted(EXPECTED["12-many-problems"])  # the retries fixed them


def test_an_answer_that_stays_unreadable_is_flagged_for_a_person(conn, embedder, batched):
    job_id, review_ids, batch, chat = batched("01-clean")
    batch.garble = {batch.requests[0]["custom_id"]}
    batch.state = "completed"

    class StillBroken(FakeChat):
        def judge(self, prompt):
            return {"verdict": "banana"}

    assert refresh(conn, embedder, job_id, batch, StillBroken()) == "finished"
    review = store.get_review(conn, review_ids[0], "legal")
    assert [f["verdict"] for f in review["findings"] if f["flagged"]] == ["unclear"]


def test_a_batch_that_is_not_done_changes_nothing(conn, embedder, batched):
    job_id, review_ids, batch, chat = batched("04-low-liability-cap")
    assert refresh(conn, embedder, job_id, batch, chat) == "submitted"
    assert store.get_review(conn, review_ids[0], "legal")["status"] == "processing"


def test_an_expired_batch_fails_its_reviews(conn, embedder, batched):
    job_id, review_ids, batch, chat = batched("04-low-liability-cap")
    batch.state = "expired"
    assert refresh(conn, embedder, job_id, batch, chat) == "failed"
    assert store.get_review(conn, review_ids[0], "legal")["status"] == "failed"


def test_refreshing_twice_finishes_once(conn, embedder, batched):
    job_id, review_ids, batch, chat = batched("04-low-liability-cap")
    batch.state = "completed"
    refresh(conn, embedder, job_id, batch, chat)
    calls = len(chat.requests)
    assert refresh(conn, embedder, job_id, batch, chat) == "finished"
    assert len(chat.requests) == calls
    assert conn.execute("SELECT count(*) FROM findings WHERE review_id = %s", (review_ids[0],)).fetchone()[0] == 10


# --- who may send what ----------------------------------------------------------------------


def test_contracts_uploaded_by_users_cannot_go_in_a_batch(conn, embedder, batched):
    with pytest.raises(jobs.BatchRefused, match="uploaded by a user"):
        batched("04-low-liability-cap", synthetic=False)
    assert conn.execute("SELECT count(*) FROM batch_jobs").fetchone()[0] == 0


def test_an_empty_or_huge_batch_is_refused(conn):
    with pytest.raises(jobs.BatchRefused):
        jobs.prepare(conn, [], "legal", "lee", FakeChat())
    with pytest.raises(jobs.BatchRefused):
        jobs.prepare(conn, list(range(1, jobs.MAX_CONTRACTS + 2)), "legal", "lee", FakeChat())


def test_a_contract_the_role_cannot_read_looks_missing(conn, embedder):
    document_id = ingest_upload(
        conn, "c.txt", (CONTRACT_DIR / "01-clean.txt").read_bytes(), embedder, synthetic=True
    )
    with pytest.raises(service.ReviewNotFound):
        jobs.prepare(conn, [document_id], "hr", "harper", FakeChat())
    with pytest.raises(service.ReviewNotFound):
        jobs.prepare(conn, [999999], "legal", "lee", FakeChat())


# --- through the API ----------------------------------------------------------------------------


@pytest.fixture
def api(conn, embedder, monkeypatch):
    monkeypatch.setattr(settings, "session_secret", SecretStr("s" * 40))
    monkeypatch.setattr(settings, "demo_password", SecretStr("test-password"))
    batch = FakeBatch()
    app.dependency_overrides[get_models] = lambda: Models(FakeChat(), embedder, ClauseAwareReranker(), batch)
    client = TestClient(app)

    def login(username):
        token = client.post("/api/login", json={"username": username, "password": "test-password"})
        return {"Authorization": f"Bearer {token.json()['token']}"}

    yield client, login, batch
    app.dependency_overrides.clear()


def test_the_batch_endpoints_from_start_to_finish(conn, embedder, api):
    client, login, batch = api
    ids = [
        ingest_upload(conn, f"{n}.txt", (CONTRACT_DIR / f"{n}.txt").read_bytes(), embedder, True)
        for n in ("01-clean", "05-free-assignment")
    ]
    started = client.post("/api/reviews/batch", json={"document_ids": ids}, headers=login("lee"))
    assert started.status_code == 202
    batch_id = started.json()["batch_id"]

    waiting = client.get(f"/api/batches/{batch_id}", headers=login("lee")).json()
    assert waiting["status"] == "submitted" and waiting["requests"]["pending"] > 0

    batch.state = "completed"
    assert client.post(f"/api/batches/{batch_id}/refresh", headers=login("priya")).status_code == 202
    done = client.get(f"/api/batches/{batch_id}", headers=login("lee")).json()
    assert done["status"] == "finished"
    assert [r["status"] for r in done["reviews"]] == ["awaiting_approval"] * 2

    queue = client.get("/api/reviews?status=awaiting_approval", headers=login("lee")).json()
    assert {item["id"] for item in queue} == set(started.json()["review_ids"])


def test_the_batch_endpoints_check_login_role_and_input(conn, embedder, api):
    client, login, _ = api
    private = ingest_upload(conn, "c.txt", (CONTRACT_DIR / "01-clean.txt").read_bytes(), embedder)
    body = {"document_ids": [private]}
    assert client.post("/api/reviews/batch", json=body).status_code == 401
    assert client.post("/api/reviews/batch", json=body, headers=login("harper")).status_code == 403
    assert client.post("/api/reviews/batch", json=body, headers=login("lee")).status_code == 422  # user upload
    assert client.post("/api/reviews/batch", json={"document_ids": []}, headers=login("lee")).status_code == 422
    assert client.post("/api/reviews/batch", json={"document_ids": [999999]}, headers=login("lee")).status_code == 404
    assert client.get("/api/batches/1", headers=login("harper")).status_code == 403
    assert client.get("/api/batches/999", headers=login("lee")).status_code == 404
    assert client.post("/api/batches/999/refresh", headers=login("lee")).status_code == 404


def test_a_restart_does_not_fail_reviews_that_are_waiting_for_a_batch(conn, embedder, batched):
    job_id, review_ids, batch, chat = batched("04-low-liability-cap")
    assert store.fail_interrupted(conn) == 0
    assert store.get_review(conn, review_ids[0], "legal")["status"] == "processing"
