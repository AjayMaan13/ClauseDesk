"""Turn one question into server-sent events (SSE).

SSE is a plain HTTP response that stays open while the server keeps writing
small text messages, each shaped like:

    event: token
    data: {"text": "Yes"}

The browser reads them as they arrive, which is how the answer appears live.

The events of one question, in order:
  step       the agent used a tool (shown as a line in the step list)
  token      a piece of answer text (shown as "Unverified")
  reset      the text so far was not the answer, drop it
  -- then exactly one of: --
  verified   the answer passed the output check; carries the final text and sources
  retracted  the answer failed the check; the browser must remove what it showed
  blocked    the question was refused before any model saw it
  -- then --
  done       totals: time, tokens, cost, steps, what was redacted
If anything breaks, one "error" event replaces all of that.

Why "unverified"? Tokens must stream before the citation check can run (it needs
the full answer), so the browser shows the text as unverified and then confirms
or retracts it.
"""

import json
import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache

from app.agents.ask_graph import AskResult, ask_events
from app.cache.embeddings import CachedEmbedder
from app.config import settings
from app.db import connect
from app.limits import record_spend
from app.openrouter import (
    OpenRouterBatch,
    OpenRouterChat,
    OpenRouterEmbedder,
    OpenRouterError,
    OpenRouterReranker,
)
from app.retrieval.hybrid import get_chunk

logger = logging.getLogger("uvicorn.error")


@dataclass(frozen=True)
class Models:
    """The model clients, created once and shared by every request."""

    chat: object
    embedder: object
    reranker: object
    batch: object = None  # only bulk review uses this one


@lru_cache  # one set of HTTP clients for the whole process
def get_models() -> Models:
    key = settings.openrouter_api_key.get_secret_value()
    return Models(
        OpenRouterChat(key), OpenRouterEmbedder(key), OpenRouterReranker(key), OpenRouterBatch(key)
    )


def _frame(event: str, data: dict) -> str:
    """One SSE message. A blank line ends it."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _finish(conn, role: str, result: AskResult, started: float) -> Iterator[str]:
    """The closing events: verified / retracted / blocked, then done."""
    if result.status in ("answered", "not_found"):
        sources = [get_chunk(conn, chunk_id, role) for chunk_id in result.citations]
        yield _frame(
            "verified",
            {
                "status": result.status,
                "answer": result.answer,
                "citations": [
                    {"id": s.chunk_id, "title": s.title, "section": s.section} for s in sources
                ],
            },
        )
    else:
        event = "blocked" if result.status == "blocked" else "retracted"
        yield _frame(event, {"message": result.answer, "reason": result.reason})

    calls = [entry for entry in result.trace if entry["type"] == "model"]
    yield _frame(
        "done",
        {
            "ms": round((time.perf_counter() - started) * 1000),
            "prompt_tokens": sum(c["prompt_tokens"] or 0 for c in calls),
            "cached_tokens": sum(c.get("cached_tokens") or 0 for c in calls),
            "cached": result.cached,  # the whole answer came from the answer cache
            "completion_tokens": sum(c["completion_tokens"] or 0 for c in calls),
            "chat_cost_usd": round(sum(c["cost"] for c in calls), 6),
            "tool_steps": len(result.tool_steps),
            "redacted": result.redacted,
            "model": result.model,
            "prompt_version": result.prompt_version,
        },
    )


def event_stream(question: str, role: str, models: Models, user: str = "unknown") -> Iterator[str]:
    """All SSE messages for one question. The role comes from the login token."""
    started = time.perf_counter()
    try:
        with connect() as conn:
            conn.autocommit = True
            embedder = CachedEmbedder(conn, models.embedder)
            for name, data in ask_events(
                conn, question, role, models.chat, embedder, models.reranker
            ):
                if name == "result":
                    spent = sum(e["cost"] or 0 for e in data.trace if e["type"] == "model")
                    record_spend(conn, user, "ask", spent)  # counts toward the daily budget
                    yield from _finish(conn, role, data, started)
                else:
                    yield _frame(name, data)
    # Details go to the log; the browser gets nothing that describes the internals.
    except OpenRouterError:
        logger.exception("ask: model service failed")
        yield _frame("error", {"message": "The model service failed. Please try again."})
    except Exception:
        logger.exception("ask: failed")
        yield _frame("error", {"message": "Something went wrong. Please try again."})
