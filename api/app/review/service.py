"""Start a review, run it up to the pause, and resume it with a person's decision.

These are the functions the API and the command line call. The graph itself is in
graph.py; the database reads and writes are in store.py.
"""

import logging

import psycopg
from langgraph.types import Command

from app.review import store
from app.review.graph import REVIEW_PROMPT_VERSION, ReviewAgent, open_graph
from app.review.schemas import Decision

logger = logging.getLogger("uvicorn.error")

REVIEW_ROLES = {"legal", "procurement"}  # roles that may review contracts


class ReviewNotFound(Exception):
    """No such review, or this role may not read its contract."""


class ReviewStateError(Exception):
    """The review is not in a state where this is allowed (for example, already decided)."""


def thread_config(review_id: int) -> dict:
    """LangGraph keeps one saved state per thread id. We use the review id."""
    return {"configurable": {"thread_id": str(review_id)}}


def start_review(conn, document_id: int, role: str, user: str, chat) -> int | None:
    """Create the review record. Returns its id, or None if the document does not
    exist or this role may not read it."""
    if role not in REVIEW_ROLES or store.get_document(conn, document_id, role) is None:
        return None
    return store.create_review(conn, document_id, user, chat.model, REVIEW_PROMPT_VERSION)


def run_review(conn, review_id: int, role: str, chat, embedder, reranker) -> None:
    """Run the graph until it pauses for approval. Never raises: a failure is
    written to the review ('failed') so it shows up in the queue instead of vanishing."""
    try:
        (document_id,) = conn.execute(
            "SELECT document_id FROM reviews WHERE id = %s", (review_id,)
        ).fetchone()
        start = {
            "review_id": review_id,
            "document_id": document_id,
            "role": role,
            "title": "",
            "clauses": {},
            "findings": [],
            "draft": "",
            "decision": {},
            "cost": 0.0,
        }
        with open_graph(ReviewAgent(conn, chat, embedder, reranker)) as graph:
            graph.invoke(start, thread_config(review_id))
    except Exception as error:
        logger.exception("review %s failed", review_id)
        store.mark_failed(conn, review_id, f"{type(error).__name__}: {error}")


def decide_review(
    conn, review_id: int, role: str, decision: Decision, chat, embedder, reranker
) -> None:
    """Resume a paused review with a person's decision.

    The decision is checked BEFORE resuming: a bad one must be refused while the
    review is still safely paused.
    """
    review = store.get_review(conn, review_id, role)
    if review is None:
        raise ReviewNotFound("no such review")
    if review["status"] != "awaiting_approval":
        raise ReviewStateError(f"the review is {review['status']}, not awaiting approval")

    try:
        with open_graph(ReviewAgent(conn, chat, embedder, reranker)) as graph:
            graph.invoke(Command(resume=decision.model_dump()), thread_config(review_id))
    except psycopg.errors.UniqueViolation:
        # Two people decided at the same moment; the database let only one win.
        raise ReviewStateError("the review was just decided by someone else") from None
