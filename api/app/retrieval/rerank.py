"""Re-order the fused candidates with a cross-encoder."""

import logging
from dataclasses import replace

from app.openrouter import OpenRouterError
from app.retrieval.hybrid import Hit

logger = logging.getLogger("uvicorn.error")


def rerank(reranker, question: str, hits: list[Hit], top_n: int = 5) -> tuple[list[Hit], bool]:
    """Return the best `top_n` and whether reranking actually happened.

    After reranking, each hit's score is the reranker's relevance score.
    A reranker outage should lower quality, not stop search.
    """
    if not hits:
        return [], False
    documents = [
        "\n".join(part for part in (hit.title, hit.section, hit.content) if part)
        for hit in hits
    ]
    try:
        order = reranker.rerank(question, documents, min(top_n, len(hits)))
    except OpenRouterError as error:
        logger.warning("rerank failed, using fused order: %s", error)
        return hits[:top_n], False
    return [replace(hits[index], score=score) for index, score in order], True
