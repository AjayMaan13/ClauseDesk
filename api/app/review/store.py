"""Every database read and write of a review, in one place.

The connection must be in autocommit mode. Where several statements must succeed
together, a `with conn.transaction()` block makes them all-or-nothing.
"""

import json

from app.limits import record_spend
from app.review.schemas import Decision


def audit(conn, user_id: str, action: str, detail: dict | None = None) -> None:
    """Add a line to the audit trail. Nothing ever updates or deletes these rows."""
    conn.execute(
        "INSERT INTO audit_events (user_id, action, detail) VALUES (%s, %s, %s)",
        (user_id, action, json.dumps(detail or {})),
    )


def get_document(conn, document_id: int, role: str) -> dict | None:
    """The document, or None if it does not exist or the role may not read it."""
    row = conn.execute(
        "SELECT id, title, doc_type FROM documents WHERE id = %s AND %s = ANY(allowed_roles)",
        (document_id, role),
    ).fetchone()
    return {"id": row[0], "title": row[1], "doc_type": row[2]} if row else None


def create_review(conn, document_id: int, user: str, model: str, prompt_version: str) -> int:
    with conn.transaction():
        (review_id,) = conn.execute(
            "INSERT INTO reviews (document_id, created_by, model, prompt_version)"
            " VALUES (%s, %s, %s, %s) RETURNING id",
            (document_id, user, model, prompt_version),
        ).fetchone()
        audit(conn, user, "review_started", {"review_id": review_id, "document_id": document_id})
    return review_id


def save_results(conn, review_id: int, findings: list[dict], draft: str, totals: dict) -> None:
    """Store what the workflow found and move the review to 'awaiting_approval'.

    `totals` is the graph state's running cost and token counts; they go in the audit line.
    """
    with conn.transaction():
        for f in findings:
            conn.execute(
                "INSERT INTO findings (review_id, rule_id, verdict, flagged, severity, chunk_id,"
                " explanation) VALUES (%s, %s, %s, %s, %s, %s, %s)",
                (
                    review_id,
                    f["rule_id"],
                    f["verdict"],
                    f["flagged"],
                    f["severity"],
                    f["chunk_id"],
                    f["explanation"],
                ),
            )
        user, model, prompt_version = conn.execute(
            "UPDATE reviews SET status = 'awaiting_approval', draft = %s WHERE id = %s"
            " RETURNING created_by, model, prompt_version",
            (draft, review_id),
        ).fetchone()
        record_spend(conn, user, "review", totals["cost"])  # counts toward the daily budget
        audit(
            conn,
            user,
            "review_ready",
            {
                "review_id": review_id,
                "flagged": sum(f["flagged"] for f in findings),
                "model": model,
                "prompt_version": prompt_version,
                "cost_usd": round(totals["cost"], 6),
                "prompt_tokens": totals["prompt_tokens"],
                "cached_tokens": totals["cached_tokens"],
            },
        )


def record_decision(conn, review_id: int, decision: Decision) -> None:
    """Store the person's decision and finish the review. The UNIQUE constraint on
    approvals.review_id makes a second decision on the same review fail."""
    status = "rejected" if decision.decision == "reject" else "approved"
    with conn.transaction():
        conn.execute(
            "INSERT INTO approvals (review_id, user_id, decision, reason, edited_draft)"
            " VALUES (%s, %s, %s, %s, %s)",
            (review_id, decision.user, decision.decision, decision.reason, decision.edited_draft),
        )
        model, prompt_version = conn.execute(
            "UPDATE reviews SET status = %s WHERE id = %s RETURNING model, prompt_version",
            (status, review_id),
        ).fetchone()
        audit(
            conn,
            decision.user,
            f"review_{decision.decision}",
            {
                "review_id": review_id,
                "reason": decision.reason,
                "model": model,
                "prompt_version": prompt_version,
            },
        )


def mark_failed(conn, review_id: int, error: str) -> None:
    with conn.transaction():
        user = conn.execute(
            "UPDATE reviews SET status = 'failed', error = %s WHERE id = %s RETURNING created_by",
            (error[:500], review_id),
        ).fetchone()[0]
        audit(conn, user, "review_failed", {"review_id": review_id})


def fail_interrupted(conn) -> int:
    """Mark reviews that were running when the server stopped as failed. Returns how many.

    A review runs in a background task inside the server process, so a restart kills
    it and nothing would ever finish it. Reviews that belong to a batch are skipped:
    they are waiting for OpenRouter, not for this process. Run this once at startup.
    This assumes ONE server process; with several, a restart of one would fail a
    review the other is still running.
    """
    rows = conn.execute(
        "SELECT id FROM reviews WHERE status = 'processing' AND id NOT IN"
        " (SELECT unnest(review_ids) FROM batch_jobs WHERE status IN ('preparing', 'submitted', 'finishing'))"
    ).fetchall()
    for (review_id,) in rows:
        mark_failed(conn, review_id, "the server restarted while this review was running; upload it again")
    return len(rows)


def get_review(conn, review_id: int, role: str) -> dict | None:
    """A review with its findings and decision, or None if it does not exist or the
    role may not read the contract."""
    row = conn.execute(
        "SELECT r.id, r.status, r.draft, r.model, r.prompt_version, r.created_by, r.created_at,"
        " r.error, d.id, d.title"
        " FROM reviews r JOIN documents d ON d.id = r.document_id"
        " WHERE r.id = %s AND %s = ANY(d.allowed_roles)",
        (review_id, role),
    ).fetchone()
    if row is None:
        return None
    review = {
        "id": row[0],
        "status": row[1],
        "draft": row[2],
        "model": row[3],
        "prompt_version": row[4],
        "created_by": row[5],
        "created_at": row[6].isoformat(),
        "error": row[7],
        "document": {"id": row[8], "title": row[9]},
    }
    review["findings"] = [
        {
            "rule_id": r[0],
            "verdict": r[1],
            "flagged": r[2],
            "severity": r[3],
            "chunk_id": r[4],
            "explanation": r[5],
        }
        for r in conn.execute(
            "SELECT rule_id, verdict, flagged, severity, chunk_id, explanation"
            " FROM findings WHERE review_id = %s ORDER BY id",
            (review_id,),
        )
    ]
    approval = conn.execute(
        "SELECT user_id, decision, reason, edited_draft, decided_at"
        " FROM approvals WHERE review_id = %s",
        (review_id,),
    ).fetchone()
    review["approval"] = (
        {
            "user": approval[0],
            "decision": approval[1],
            "reason": approval[2],
            "edited_draft": approval[3],
            "decided_at": approval[4].isoformat(),
        }
        if approval
        else None
    )
    return review


def list_reviews(conn, role: str, status: str | None = None, limit: int = 100) -> list[dict]:
    """The approval queue: newest first, only contracts this role may read."""
    status_filter = "AND r.status = %(status)s" if status else ""
    rows = conn.execute(
        f"""
        SELECT r.id, r.status, r.created_by, r.created_at, d.title,
               count(f.id) FILTER (WHERE f.flagged),
               count(f.id) FILTER (WHERE f.flagged AND f.severity = 'high')
        FROM reviews r
        JOIN documents d ON d.id = r.document_id
        LEFT JOIN findings f ON f.review_id = r.id
        WHERE %(role)s = ANY(d.allowed_roles) {status_filter}
        GROUP BY r.id, d.title
        ORDER BY r.id DESC
        LIMIT %(limit)s
        """,
        {"role": role, "status": status, "limit": limit},
    ).fetchall()
    return [
        {
            "id": r[0],
            "status": r[1],
            "created_by": r[2],
            "created_at": r[3].isoformat(),
            "title": r[4],
            "flagged": r[5],
            "high_severity": r[6],
        }
        for r in rows
    ]


def list_audit(conn, limit: int = 200) -> list[dict]:
    """The audit trail, newest first."""
    rows = conn.execute(
        "SELECT id, at, user_id, action, detail FROM audit_events ORDER BY id DESC LIMIT %s",
        (limit,),
    ).fetchall()
    return [
        {"id": r[0], "at": r[1].isoformat(), "user": r[2], "action": r[3], "detail": r[4]}
        for r in rows
    ]
