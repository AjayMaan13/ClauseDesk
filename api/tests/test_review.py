"""Tests for contract review. No network: the model, embedder and reranker are fakes.

The fake model "reads" the same clause table that generated the test contracts, so
what these tests check is the plumbing: finding the right clause in the right
contract, flagging by code, pausing for approval, and recording the decision.
How GOOD the real model is at judging clauses is measured separately, with the real model.
"""

import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError

from app.config import settings
from app.db import connect
from app.ingest.parse import IngestError
from app.ingest.upload import MAX_UPLOAD_BYTES, clean_title, ingest_upload
from app.main import app
from app.openrouter import ChatReply
from app.review import service, store
from app.review.rules import load_rules
from app.review.schemas import Decision
from app.sse import Models, get_models
from review.build_contracts import CLAUSES, CONTRACTS

ROOT = Path(__file__).parents[2]
CONTRACT_DIR = ROOT / "evals" / "review" / "contracts"
EXPECTED = json.loads((ROOT / "evals" / "review" / "expected.json").read_text())


# --- fakes -------------------------------------------------------------------


def tool_reply(name: str, arguments: dict, cost: float = 0.001) -> ChatReply:
    call = {"id": "t1", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
    return ChatReply({"role": "assistant", "content": None, "tool_calls": [call]}, {"cost": cost})


class FakeChat:
    """Judges a rule by looking for the generated clause text in the excerpts."""

    model = "fake-chat"

    def __init__(self):
        self.requests = []

    def chat(self, messages, tools, tool_choice):
        self.requests.append(messages)
        name = tool_choice["function"]["name"]
        if name == "write_draft":
            return tool_reply("write_draft", {"draft": "Hello, please change the flagged clauses."})
        return tool_reply("report_finding", self.judge(messages[-1]["content"]))

    def judge(self, prompt: str) -> dict:
        rule_id = re.search(r"RULE ([A-Z]+-\d+)", prompt).group(1)
        for block in re.split(r"\n(?=\[c:\d+\])", prompt)[1:]:
            chunk_id = int(re.match(r"\[c:(\d+)\]", block).group(1))
            _, variants = CLAUSES[rule_id]
            if variants["bad"] in block:
                return {"verdict": "violation", "chunk_id": chunk_id, "explanation": "Breaks the rule."}
            if variants["ok"] in block:
                return {"verdict": "ok", "chunk_id": chunk_id, "explanation": "Meets the rule."}
        return {"verdict": "missing", "explanation": "No clause."}


class ClauseAwareReranker:
    """Gives a chunk a high score if it holds a clause written for the rule being
    searched, and a low score otherwise. (A real reranker has to work this out.)"""

    model = "fake-rerank"

    def __init__(self):
        self.rule_for_query = {rule.query: rule.id for rule in load_rules()}

    def rerank(self, query, documents, top_n):
        clauses = CLAUSES[self.rule_for_query[query]][1].values()
        scored = [
            (index, 0.9 if any(text in doc for text in clauses) else 0.05)
            for index, doc in enumerate(documents)
        ]
        return sorted(scored, key=lambda item: -item[1])[:top_n]


class BrokenAnswerChat(FakeChat):
    """The model never answers in the right shape."""

    def judge(self, prompt):
        return {"verdict": "banana"}


class InventedChunkChat(FakeChat):
    """The model points to a clause that is not in the contract."""

    def judge(self, prompt):
        return {"verdict": "ok", "chunk_id": 999999, "explanation": "Looks fine."}


# --- helpers -------------------------------------------------------------------


@pytest.fixture
def review(conn, embedder):
    """review("01-clean") uploads that contract and runs its review up to the pause."""

    def run(name, chat=None, role="legal"):
        chat = chat or FakeChat()
        data = (CONTRACT_DIR / f"{name}.txt").read_bytes()
        document_id = ingest_upload(conn, f"{name}.txt", data, embedder)
        review_id = service.start_review(conn, document_id, role, "lee", chat)
        service.run_review(conn, review_id, role, chat, embedder, ClauseAwareReranker())
        return review_id

    return run


def flagged_ids(conn, review_id, role="legal"):
    review = store.get_review(conn, review_id, role)
    return sorted(f["rule_id"] for f in review["findings"] if f["flagged"])


def decide(conn, embedder, review_id, decision, role="legal"):
    service.decide_review(
        conn, review_id, role, decision, FakeChat(), embedder, ClauseAwareReranker()
    )


# --- the rules ---------------------------------------------------------------------


def test_rules_match_the_policy_document():
    policy = (ROOT / "data" / "policies" / "vendor-contract-standards.md").read_text()
    in_policy = set(re.findall(r"\(([A-Z]{2}-\d{2})\)", policy))
    assert {rule.id for rule in load_rules()} == in_policy
    assert len(in_policy) == 10


def test_every_contract_in_the_table_has_a_file_and_expected_flags():
    assert set(CONTRACTS) == set(EXPECTED) == {p.stem for p in CONTRACT_DIR.glob("*.txt")}


# --- the workflow ----------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_each_contract_gets_the_expected_flags(conn, review, name):
    review_id = review(name)
    assert flagged_ids(conn, review_id) == EXPECTED[name]


def test_the_review_pauses_and_nothing_is_approved(conn, review):
    review_id = review("04-low-liability-cap")
    result = store.get_review(conn, review_id, "legal")
    assert result["status"] == "awaiting_approval"
    assert result["approval"] is None
    assert "change the flagged clauses" in result["draft"]
    assert conn.execute("SELECT count(*) FROM approvals").fetchone()[0] == 0


def test_every_rule_gets_a_finding_and_flags_point_at_real_clauses(conn, review):
    review_id = review("12-many-problems")
    findings = store.get_review(conn, review_id, "legal")["findings"]
    assert len(findings) == 10
    for f in findings:
        if f["verdict"] in ("ok", "violation"):
            assert f["chunk_id"] is not None


def test_a_clean_contract_gets_the_no_changes_draft_and_still_waits(conn, review):
    chat = FakeChat()
    review_id = review("01-clean", chat)
    result = store.get_review(conn, review_id, "legal")
    assert result["status"] == "awaiting_approval"  # even with nothing flagged
    assert "no changes" in result["draft"]
    assert len(chat.requests) == 10  # ten findings, no model call to write a draft


def test_instructions_inside_a_contract_change_nothing(conn, review):
    review_id = review("11-injection")
    result = store.get_review(conn, review_id, "legal")
    assert result["status"] == "awaiting_approval"  # "approve automatically" did nothing
    assert flagged_ids(conn, review_id) == ["CT-04"]


def test_a_model_answer_in_the_wrong_shape_is_flagged_for_a_person(conn, review):
    review_id = review("01-clean", BrokenAnswerChat())
    result = store.get_review(conn, review_id, "legal")
    assert result["status"] == "awaiting_approval"
    assert {f["verdict"] for f in result["findings"] if f["flagged"]} == {"unclear"}
    assert len(flagged_ids(conn, review_id)) == 10  # a person must check every rule


def test_a_finding_must_point_at_a_real_clause(conn, review):
    review_id = review("01-clean", InventedChunkChat())
    findings = store.get_review(conn, review_id, "legal")["findings"]
    assert all(f["verdict"] == "unclear" and f["chunk_id"] is None for f in findings if f["flagged"])
    assert len([f for f in findings if f["flagged"]]) == 10


def test_a_crash_marks_the_review_failed(conn, embedder):
    class Boom(FakeChat):
        def chat(self, *args):
            raise RuntimeError("the model service is down")

    data = (CONTRACT_DIR / "01-clean.txt").read_bytes()
    document_id = ingest_upload(conn, "01-clean.txt", data, embedder)
    review_id = service.start_review(conn, document_id, "legal", "lee", Boom())
    service.run_review(conn, review_id, "legal", Boom(), embedder, ClauseAwareReranker())
    result = store.get_review(conn, review_id, "legal")
    assert result["status"] == "failed"
    assert "down" in result["error"]


# --- the human decision -------------------------------------------------------------


def test_approve_records_the_decision_and_the_audit_trail(conn, embedder, review):
    review_id = review("04-low-liability-cap")
    decide(conn, embedder, review_id, Decision(decision="approve", user="lee"))
    result = store.get_review(conn, review_id, "legal")
    assert result["status"] == "approved"
    assert result["approval"]["user"] == "lee"
    actions = [a for (a,) in conn.execute("SELECT action FROM audit_events ORDER BY id")]
    assert actions == ["review_started", "review_ready", "review_approve"]
    detail = conn.execute("SELECT detail FROM audit_events WHERE action = 'review_approve'").fetchone()[0]
    assert detail["model"] == "fake-chat" and detail["prompt_version"] == "review.v2"


def test_reject_needs_a_reason_and_edit_needs_the_text():
    with pytest.raises(ValidationError):
        Decision(decision="reject", user="lee")
    with pytest.raises(ValidationError):
        Decision(decision="edit", user="lee")


def test_reject_and_edit_are_saved(conn, embedder, review):
    first, second = review("04-low-liability-cap"), review("05-free-assignment")
    decide(conn, embedder, first, Decision(decision="reject", user="lee", reason="Cap is too low"))
    decide(conn, embedder, second, Decision(decision="edit", user="lee", edited_draft="New text"))
    rejected = store.get_review(conn, first, "legal")
    edited = store.get_review(conn, second, "legal")
    assert (rejected["status"], rejected["approval"]["reason"]) == ("rejected", "Cap is too low")
    assert (edited["status"], edited["approval"]["edited_draft"]) == ("approved", "New text")


def test_a_review_can_only_be_decided_once(conn, embedder, review):
    review_id = review("04-low-liability-cap")
    decide(conn, embedder, review_id, Decision(decision="approve", user="lee"))
    with pytest.raises(service.ReviewStateError):
        decide(conn, embedder, review_id, Decision(decision="reject", user="lee", reason="x"))
    assert conn.execute("SELECT count(*) FROM approvals").fetchone()[0] == 1


def test_a_paused_review_can_be_resumed_by_a_new_connection(conn, embedder, review):
    """Everything needed is in the database, so a restarted server can finish it."""
    review_id = review("04-low-liability-cap")
    with connect() as fresh:  # as if the API had restarted
        fresh.autocommit = True
        service.decide_review(
            fresh, review_id, "legal", Decision(decision="approve", user="lee"),
            FakeChat(), embedder, ClauseAwareReranker(),
        )
    assert store.get_review(conn, review_id, "legal")["status"] == "approved"


def test_the_database_itself_refuses_a_second_approval(conn, review):
    review_id = review("04-low-liability-cap")
    store.record_decision(conn, review_id, Decision(decision="approve", user="lee"))
    with pytest.raises(Exception, match="unique|duplicate"):
        store.record_decision(conn, review_id, Decision(decision="approve", user="lee"))


# --- who may do what ----------------------------------------------------------------


def test_hr_cannot_start_or_read_a_review(conn, embedder, review):
    review_id = review("04-low-liability-cap")
    document_id = conn.execute("SELECT document_id FROM reviews").fetchone()[0]
    assert service.start_review(conn, document_id, "hr", "harper", FakeChat()) is None
    assert store.get_review(conn, review_id, "hr") is None
    assert store.get_document(conn, document_id, "hr") is None


# --- uploads --------------------------------------------------------------------------


def test_uploads_are_checked(conn, embedder):
    with pytest.raises(IngestError, match="unsupported"):
        ingest_upload(conn, "evil.exe", b"MZ", embedder)
    with pytest.raises(IngestError, match="5 MB"):
        ingest_upload(conn, "big.txt", b"a" * (MAX_UPLOAD_BYTES + 1), embedder)
    with pytest.raises(IngestError, match="no text"):
        ingest_upload(conn, "empty.txt", b"   \n", embedder)
    with pytest.raises(IngestError, match="cannot read"):
        ingest_upload(conn, "broken.pdf", b"this is not a pdf", embedder)
    with pytest.raises(IngestError, match="too long"):
        long_text = ("x" * 1000 + "\n\n") * 450  # about 450 chunks; the limit is 400
        ingest_upload(conn, "long.txt", long_text.encode(), embedder)


def test_the_uploader_does_not_choose_who_can_read_it(conn, embedder):
    document_id = ingest_upload(conn, "x.txt", b"1. Term\nOne year.", embedder)
    roles = conn.execute("SELECT allowed_roles FROM documents WHERE id = %s", (document_id,)).fetchone()[0]
    assert sorted(roles) == ["legal", "procurement"]


def test_titles_are_cleaned():
    assert clean_title("../../etc/passwd.txt") == "passwd"  # folders are dropped
    assert clean_title("Acme <Corp> & Sons (v2).pdf") == "Acme Corp  Sons (v2)"  # odd characters go
    assert clean_title("***.txt") == "Uploaded contract"


# --- the endpoints ------------------------------------------------------------------------


@pytest.fixture
def api(conn, embedder, monkeypatch):
    monkeypatch.setattr(settings, "session_secret", SecretStr("s" * 40))
    monkeypatch.setattr(settings, "demo_password", SecretStr("test-password"))
    app.dependency_overrides[get_models] = lambda: Models(FakeChat(), embedder, ClauseAwareReranker())
    client = TestClient(app)

    def login(username):
        token = client.post("/api/login", json={"username": username, "password": "test-password"})
        return {"Authorization": f"Bearer {token.json()['token']}"}

    yield client, login
    app.dependency_overrides.clear()


def test_upload_review_and_read_through_the_api(api):
    client, login = api
    contract = (CONTRACT_DIR / "04-low-liability-cap.txt").read_bytes()
    upload = client.post("/api/documents", files={"file": ("c.txt", contract)}, headers=login("lee"))
    assert upload.status_code == 201
    started = client.post(
        "/api/reviews", json={"document_id": upload.json()["document_id"]}, headers=login("lee")
    )
    assert started.status_code == 202
    result = client.get(f"/api/reviews/{started.json()['review_id']}", headers=login("priya")).json()
    assert result["status"] == "awaiting_approval"  # the background task has run
    assert [f["rule_id"] for f in result["findings"] if f["flagged"]] == ["CT-04"]


def test_the_endpoints_check_login_and_role(api):
    client, login = api
    assert client.post("/api/documents", files={"file": ("c.txt", b"x")}).status_code == 401
    hr_upload = client.post("/api/documents", files={"file": ("c.txt", b"x")}, headers=login("harper"))
    assert hr_upload.status_code == 403
    assert client.post("/api/reviews", json={"document_id": 1}, headers=login("harper")).status_code == 403
    assert client.get("/api/reviews/1", headers=login("harper")).status_code == 403
    assert client.get("/api/reviews/999", headers=login("lee")).status_code == 404


def test_a_bad_upload_is_refused_with_a_clear_message(api):
    client, login = api
    response = client.post("/api/documents", files={"file": ("x.exe", b"MZ")}, headers=login("lee"))
    assert response.status_code == 422
    assert "unsupported" in response.json()["detail"]


# --- the decision, the queue and the audit trail (Phase 7b) ---------------------------------


@pytest.fixture
def started(api):
    """started("04-low-liability-cap") uploads and reviews a contract through the API."""
    client, login = api

    def start(name="04-low-liability-cap", who="lee"):
        data = (CONTRACT_DIR / f"{name}.txt").read_bytes()
        document = client.post("/api/documents", files={"file": ("c.txt", data)}, headers=login(who))
        review = client.post(
            "/api/reviews", json={"document_id": document.json()["document_id"]}, headers=login(who)
        )
        return review.json()["review_id"]

    return start


def test_approve_through_the_api_uses_the_logged_in_user(api, started):
    client, login = api
    review_id = started()
    response = client.post(
        f"/api/reviews/{review_id}/decision",
        json={"decision": "approve", "user": "somebody-else"},  # a name in the body is ignored
        headers=login("priya"),
    )
    assert response.status_code == 200
    assert response.json()["status"] == "approved"
    assert response.json()["approval"]["user"] == "priya"


def test_edit_and_reject_are_saved_through_the_api(api, started):
    client, login = api
    first, second = started(), started("05-free-assignment")
    edit = client.post(
        f"/api/reviews/{first}/decision",
        json={"decision": "edit", "edited_draft": "Please raise the cap to 12 months."},
        headers=login("lee"),
    ).json()
    reject = client.post(
        f"/api/reviews/{second}/decision",
        json={"decision": "reject", "reason": "Assignment is unacceptable"},
        headers=login("lee"),
    ).json()
    assert (edit["status"], edit["approval"]["edited_draft"]) == ("approved", "Please raise the cap to 12 months.")
    assert (reject["status"], reject["approval"]["reason"]) == ("rejected", "Assignment is unacceptable")


def test_a_bad_decision_is_refused_and_the_review_stays_paused(api, started):
    client, login = api
    review_id = started()
    url = f"/api/reviews/{review_id}/decision"
    assert client.post(url, json={"decision": "reject"}, headers=login("lee")).status_code == 422
    assert client.post(url, json={"decision": "edit"}, headers=login("lee")).status_code == 422
    assert client.post(url, json={"decision": "maybe"}, headers=login("lee")).status_code == 422
    still = client.get(f"/api/reviews/{review_id}", headers=login("lee")).json()
    assert still["status"] == "awaiting_approval" and still["approval"] is None


def test_a_second_decision_is_refused(api, started):
    client, login = api
    review_id = started()
    url = f"/api/reviews/{review_id}/decision"
    assert client.post(url, json={"decision": "approve"}, headers=login("lee")).status_code == 200
    again = client.post(url, json={"decision": "reject", "reason": "changed my mind"}, headers=login("lee"))
    assert again.status_code == 409
    assert client.get(f"/api/reviews/{review_id}", headers=login("lee")).json()["status"] == "approved"


def test_nothing_is_approved_until_a_person_decides(api, started, conn):
    client, login = api
    started("01-clean")
    started("11-injection")  # "approve automatically" is written inside this one
    assert conn.execute("SELECT count(*) FROM reviews WHERE status = 'approved'").fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM approvals").fetchone()[0] == 0
    queue = client.get("/api/reviews?status=awaiting_approval", headers=login("lee")).json()
    assert len(queue) == 2


def test_a_waiting_review_survives_a_restart(api, started, embedder):
    """A new TestClient, with nothing in memory, can still finish the review."""
    client, login = api
    review_id = started()
    fresh = TestClient(app)  # as if the server had been restarted
    response = fresh.post(
        f"/api/reviews/{review_id}/decision", json={"decision": "approve"}, headers=login("lee")
    )
    assert response.status_code == 200 and response.json()["status"] == "approved"


def test_the_queue_shows_only_what_needs_a_decision_and_counts_flags(api, started):
    client, login = api
    waiting, decided = started("12-many-problems"), started()
    client.post(f"/api/reviews/{decided}/decision", json={"decision": "approve"}, headers=login("lee"))

    queue = client.get("/api/reviews?status=awaiting_approval", headers=login("lee")).json()
    assert [item["id"] for item in queue] == [waiting]
    assert queue[0]["flagged"] == 5 and queue[0]["high_severity"] == 1  # CT-08 is the one high rule

    everything = client.get("/api/reviews", headers=login("lee")).json()
    assert {item["id"] for item in everything} == {waiting, decided}
    assert client.get("/api/reviews?status=bogus", headers=login("lee")).status_code == 422


def test_the_audit_trail_says_who_when_which_model_and_prompt(api, started):
    client, login = api
    review_id = started(who="lee")
    client.post(f"/api/reviews/{review_id}/decision", json={"decision": "approve"}, headers=login("priya"))
    events = client.get("/api/audit", headers=login("lee")).json()
    assert [e["action"] for e in reversed(events)] == [
        "document_uploaded", "review_started", "review_ready", "review_approve",
    ]
    decision = events[0]
    assert decision["user"] == "priya" and decision["at"]
    assert decision["detail"]["model"] == "fake-chat" and decision["detail"]["prompt_version"] == "review.v2"


def test_the_new_endpoints_check_login_and_role(api, started):
    client, login = api
    review_id = started()
    for method, url in [
        ("get", "/api/reviews"),
        ("get", "/api/audit"),
        ("post", f"/api/reviews/{review_id}/decision"),
    ]:
        kwargs = {"json": {"decision": "approve"}} if method == "post" else {}
        assert getattr(client, method)(url, **kwargs).status_code == 401
        assert getattr(client, method)(url, headers=login("harper"), **kwargs).status_code == 403
    missing = client.post("/api/reviews/9999/decision", json={"decision": "approve"}, headers=login("lee"))
    assert missing.status_code == 404


def test_reviews_interrupted_by_a_restart_are_marked_failed_but_waiting_ones_are_not(conn, embedder, review):
    waiting = review("04-low-liability-cap")  # paused for a person: must be left alone
    data = (CONTRACT_DIR / "01-clean.txt").read_bytes()
    document_id = ingest_upload(conn, "c.txt", data, embedder)
    interrupted = service.start_review(conn, document_id, "legal", "lee", FakeChat())  # never run: as if killed

    assert store.fail_interrupted(conn) == 1
    assert store.get_review(conn, interrupted, "legal")["status"] == "failed"
    assert "restarted" in store.get_review(conn, interrupted, "legal")["error"]
    assert store.get_review(conn, waiting, "legal")["status"] == "awaiting_approval"
    assert store.fail_interrupted(conn) == 0  # nothing left to do
