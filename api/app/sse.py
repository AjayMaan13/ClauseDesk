"""Turn one question into server-sent events.

step, token and reset arrive while the agent works. Then exactly one of
verified, retracted or blocked, followed by done. error replaces them on failure.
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
from app.openrouter import (
    OpenRouterChat,
    OpenRouterEmbedder,
    OpenRouterError,
    OpenRouterReranker,
)
from app.retrieval.hybrid import get_chunk

logger = logging.getLogger("uvicorn.error")


@dataclass(frozen=True)
class Models:
    chat: object
    embedder: object
    reranker: object


@lru_cache  # one set of HTTP clients for the whole process
def get_models() -> Models:
    key = settings.openrouter_api_key.get_secret_value()
    return Models(OpenRouterChat(key), OpenRouterEmbedder(key), OpenRouterReranker(key))


def _frame(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _finish(conn, role: str, result: AskResult, started: float) -> Iterator[str]:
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
            "completion_tokens": sum(c["completion_tokens"] or 0 for c in calls),
            "chat_cost_usd": round(sum(c["cost"] for c in calls), 6),
            "tool_steps": len(result.tool_steps),
            "redacted": result.redacted,
            "model": result.model,
            "prompt_version": result.prompt_version,
        },
    )


def event_stream(question: str, role: str, models: Models) -> Iterator[str]:
    started = time.perf_counter()
    try:
        with connect() as conn:
            conn.autocommit = True
            embedder = CachedEmbedder(conn, models.embedder)
            for name, data in ask_events(
                conn, question, role, models.chat, embedder, models.reranker
            ):
                if name == "result":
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
