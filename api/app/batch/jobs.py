"""Bulk contract review through OpenRouter's batch service.

A normal review asks the model ten questions one after another (one per rule).
A batch review sends all of those questions, for many contracts, in ONE request.
It costs about half as much, but the answers can take up to 24 hours. So it is
for bulk work where waiting is fine, never for a live demo.

The life of a batch:

  prepare   create a batch job and one review per contract (status 'processing')
  submit    find each rule's clauses, send one request per rule to OpenRouter
  refresh   ask OpenRouter if it is done. When it is: store every answer, ask
            AGAIN (normally, one request each) only for the ones that failed,
            then finish each review. Finishing means the usual last steps:
            draft the reply, then pause for a person.

So a batch result lands in the same approval queue as any other review, and a
person still decides. Each question is labelled with a custom_id such as
"review-7-CT-04" (review 7, rule CT-04) so its answer can be matched back.

Privacy: OpenRouter stores batch requests and results for 30 days and does not
accept our "do not keep my data" setting here. So only public or synthetic
contracts may be sent. Contracts that a user uploaded are refused.
"""

import json
import logging

from app.openrouter import BATCH_FINAL
from app.review import service, store
from app.review.graph import REVIEW_PROMPT_VERSION, ReviewAgent, compare_request, read_finding
from app.review.schemas import FindingReport

logger = logging.getLogger("uvicorn.error")

MAX_CONTRACTS = 50  # per batch: 500 questions


class BatchRefused(Exception):
    """This batch may not be started (nothing to review, too many, or private contracts)."""


# --- step 1: prepare ---------------------------------------------------------


def prepare(conn, document_ids: list[int], role: str, user: str, chat) -> tuple[int, list[int]]:
    """Create the batch job and one review per contract. Fast: no model is called.
    Returns (batch job id, review ids). Raises service.ReviewNotFound or BatchRefused."""
    ids = list(dict.fromkeys(document_ids))  # the same contract twice is reviewed once
    if not ids or len(ids) > MAX_CONTRACTS:
        raise BatchRefused(f"send between 1 and {MAX_CONTRACTS} contracts")

    for document_id in ids:  # missing and forbidden look the same
        if store.get_document(conn, document_id, role) is None or role not in service.REVIEW_ROLES:
            raise service.ReviewNotFound("no such contract")

    private = conn.execute(
        "SELECT id FROM documents WHERE id = ANY(%s) AND NOT is_synthetic"
        " AND source_path LIKE 'uploads/%%' ORDER BY id",
        (ids,),
    ).fetchall()
    if private:
        listed = ", ".join(str(row[0]) for row in private)
        raise BatchRefused(
            f"contracts {listed} were uploaded by a user and may not be sent in a batch"
            " (OpenRouter keeps batch data for 30 days); only public or synthetic contracts can"
        )

    with conn.transaction():
        (job_id,) = conn.execute(
            "INSERT INTO batch_jobs (role, created_by, model, prompt_version)"
            " VALUES (%s, %s, %s, %s) RETURNING id",
            (role, user, chat.model, REVIEW_PROMPT_VERSION),
        ).fetchone()
        review_ids = [store.create_review(conn, d, user, chat.model, REVIEW_PROMPT_VERSION) for d in ids]
        conn.execute("UPDATE batch_jobs SET review_ids = %s WHERE id = %s", (review_ids, job_id))
    return job_id, review_ids


# --- step 2: submit ----------------------------------------------------------


def submit(conn, job_id: int, batch, chat, embedder, reranker) -> None:
    """Find each rule's clauses, then send every question to OpenRouter in one batch.
    Slow (it searches ten times per contract), so the API runs it in the background.
    Never raises: a failure marks the job and its reviews as failed."""
    try:
        role, user, review_ids = conn.execute(
            "SELECT role, created_by, review_ids FROM batch_jobs WHERE id = %s", (job_id,)
        ).fetchone()
        agent = ReviewAgent(conn, chat, embedder, reranker)

        requests = []
        for review_id in review_ids:
            (document_id,) = conn.execute(
                "SELECT document_id FROM reviews WHERE id = %s", (review_id,)
            ).fetchone()
            found = agent.retrieve_rules({"document_id": document_id, "role": role, "clauses": {}})
            for rule in agent.rules:
                excerpts = found["clauses"][rule.id]
                if not excerpts:
                    continue  # nothing to ask: the review itself will say "missing"
                custom_id = f"review-{review_id}-{rule.id}"
                requests.append(
                    {"custom_id": custom_id, "body": batch.request_body(*compare_request(rule, excerpts))}
                )
                conn.execute(
                    "INSERT INTO batch_requests (batch_job_id, custom_id, review_id, rule_id, excerpts)"
                    " VALUES (%s, %s, %s, %s, %s)",
                    (job_id, custom_id, review_id, rule.id, json.dumps(excerpts)),
                )

        openrouter_id = batch.submit(requests) if requests else None
        conn.execute(
            "UPDATE batch_jobs SET status = 'submitted', openrouter_id = %s WHERE id = %s",
            (openrouter_id, job_id),
        )
        store.audit(
            conn, user, "batch_submitted",
            {"batch_id": job_id, "contracts": len(review_ids), "requests": len(requests)},
        )
    except Exception as error:
        logger.exception("batch %s could not be submitted", job_id)
        fail_job(conn, job_id, f"{type(error).__name__}: {error}")


def fail_job(conn, job_id: int, message: str) -> None:
    """Mark the job and every review in it that is still waiting as failed."""
    user, review_ids = conn.execute(
        "UPDATE batch_jobs SET status = 'failed', error = %s, finished_at = now() WHERE id = %s"
        " RETURNING created_by, review_ids",
        (message[:500], job_id),
    ).fetchone()
    for review_id in review_ids:
        waiting = conn.execute(
            "SELECT 1 FROM reviews WHERE id = %s AND status = 'processing'", (review_id,)
        ).fetchone()
        if waiting:
            store.mark_failed(conn, review_id, message)
    store.audit(conn, user, "batch_failed", {"batch_id": job_id, "error": message[:200]})


# --- step 3: refresh ---------------------------------------------------------


def refresh(conn, job_id: int, batch, chat, embedder, reranker) -> str:
    """Check on a batch; if OpenRouter has finished it, finish the reviews.
    Safe to call at any time and as often as you like. Returns the job's status."""
    job = conn.execute(
        "SELECT status, openrouter_id FROM batch_jobs WHERE id = %s", (job_id,)
    ).fetchone()
    if job is None:
        raise service.ReviewNotFound("no such batch")
    status, openrouter_id = job
    if status != "submitted":
        return status

    outcome, detail, total_cost = "completed", "", 0.0
    if openrouter_id:
        info = batch.status(openrouter_id)
        if info["status"] not in BATCH_FINAL:
            return "submitted"  # still running
        outcome, detail = info["status"], str((info.get("error") or {}).get("message") or "")
        total_cost = float((info.get("usage") or {}).get("cost") or 0)

    # Only one caller may finish the job, even if two refresh at the same moment.
    claimed = conn.execute(
        "UPDATE batch_jobs SET status = 'finishing' WHERE id = %s AND status = 'submitted' RETURNING id",
        (job_id,),
    ).fetchone()
    if claimed is None:
        return "finishing"

    try:
        if outcome != "completed":
            fail_job(conn, job_id, f"the batch {outcome}. {detail}".strip())
            return "failed"
        rows = batch.results(openrouter_id) if openrouter_id else []
        store_results(conn, job_id, rows, total_cost)
        finish_reviews(conn, job_id, chat, embedder, reranker)
    except Exception:
        # Put it back, so the next refresh tries again instead of leaving it stuck.
        conn.execute("UPDATE batch_jobs SET status = 'submitted' WHERE id = %s", (job_id,))
        raise
    return "finished"


def read_row(row: dict) -> tuple[str | None, FindingReport | None, int, str | None]:
    """One result row from OpenRouter -> (custom_id, checked answer, tokens used, error)."""
    custom_id = row.get("custom_id")
    if row.get("error"):
        return custom_id, None, 0, str(row["error"].get("message") or row["error"])[:300]
    response = row.get("response") or {}
    body = response.get("body") or response
    try:
        tool_calls = body["choices"][0]["message"].get("tool_calls") or []
    except (KeyError, IndexError, TypeError):
        return custom_id, None, 0, "the result had no message"
    tokens = (body.get("usage") or {}).get("total_tokens") or 0
    report = read_finding(tool_calls)
    return custom_id, report, tokens, None if report else "the answer could not be read"


def store_results(conn, job_id: int, rows: list[dict], total_cost: float = 0.0) -> None:
    """Match each answer to its question by custom_id. Anything that got no usable
    answer is marked 'failed' so it can be asked again.

    OpenRouter reports the cost of the whole batch, not of each question, so the
    total is shared out by tokens used."""
    parsed = [read_row(row) for row in rows]
    all_tokens = sum(tokens for _, _, tokens, _ in parsed) or 1
    for custom_id, report, tokens, error in parsed:
        conn.execute(
            "UPDATE batch_requests SET status = %s, report = %s, cost = %s, error = %s"
            " WHERE batch_job_id = %s AND custom_id = %s",
            (
                "done" if report else "failed",
                report.model_dump_json() if report else None,
                total_cost * tokens / all_tokens,
                error,
                job_id,
                custom_id,
            ),
        )
    conn.execute(  # a question with no row at all in the results also counts as failed
        "UPDATE batch_requests SET status = 'failed', error = 'no result came back'"
        " WHERE batch_job_id = %s AND status = 'pending'",
        (job_id,),
    )


# --- step 4: finish ----------------------------------------------------------


def finish_reviews(conn, job_id: int, chat, embedder, reranker) -> None:
    role, user, review_ids = conn.execute(
        "SELECT role, created_by, review_ids FROM batch_jobs WHERE id = %s", (job_id,)
    ).fetchone()
    agent = ReviewAgent(conn, chat, embedder, reranker)
    rules = {rule.id: rule for rule in agent.rules}
    retried = 0

    for review_id in review_ids:
        status = conn.execute("SELECT status FROM reviews WHERE id = %s", (review_id,)).fetchone()[0]
        if status != "processing":
            continue  # already finished by an earlier, interrupted refresh

        clauses = {rule_id: [] for rule_id in rules}  # every rule has an entry, even if empty
        reports: dict = {}
        cost = 0.0
        rows = conn.execute(
            "SELECT id, rule_id, excerpts, status, report, cost FROM batch_requests"
            " WHERE batch_job_id = %s AND review_id = %s",
            (job_id, review_id),
        ).fetchall()
        for request_id, rule_id, excerpts, request_status, report, spent in rows:
            clauses[rule_id] = excerpts
            if request_status == "done":
                reports[rule_id] = FindingReport.model_validate(report)
                cost += float(spent or 0)
            else:
                # Ask again, just this one question, the normal way.
                answer, used = agent.ask_model(rules[rule_id], excerpts)
                reports[rule_id] = answer  # None if still unreadable: the review will say "unclear"
                cost += used.cost
                retried += 1
                conn.execute("UPDATE batch_requests SET retried = true WHERE id = %s", (request_id,))

        service.run_review(conn, review_id, role, chat, embedder, reranker, clauses, reports, cost)

    conn.execute(
        "UPDATE batch_jobs SET status = 'finished', finished_at = now() WHERE id = %s", (job_id,)
    )
    store.audit(
        conn, user, "batch_finished",
        {"batch_id": job_id, "contracts": len(review_ids), "asked_again": retried},
    )


# --- looking at a batch -----------------------------------------------------


def describe(conn, job_id: int) -> dict | None:
    row = conn.execute(
        "SELECT status, created_by, created_at, finished_at, error, review_ids, openrouter_id"
        " FROM batch_jobs WHERE id = %s",
        (job_id,),
    ).fetchone()
    if row is None:
        return None
    counts = dict(
        conn.execute(
            "SELECT status, count(*) FROM batch_requests WHERE batch_job_id = %s GROUP BY status",
            (job_id,),
        ).fetchall()
    )
    reviews = conn.execute(
        "SELECT id, status FROM reviews WHERE id = ANY(%s) ORDER BY id", (row[5],)
    ).fetchall()
    return {
        "id": job_id,
        "status": row[0],
        "created_by": row[1],
        "created_at": row[2].isoformat(),
        "finished_at": row[3].isoformat() if row[3] else None,
        "error": row[4],
        "requests": {"pending": 0, "done": 0, "failed": 0, **counts},
        "reviews": [{"id": r[0], "status": r[1]} for r in reviews],
        "openrouter_id": row[6],
    }
