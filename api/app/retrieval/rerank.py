"""Re-order the fused candidates with a reranker.

Keyword and vector search each look at the question and a chunk separately.
A reranker reads the question and a chunk TOGETHER and scores how well the chunk
answers it. That is slower and costs money, so it only sees the top 20.
"""

import logging
from dataclasses import replace

from app.openrouter import OpenRouterError
from app.retrieval.hybrid import Hit

logger = logging.getLogger("uvicorn.error")


def rerank(reranker, question: str, hits: list[Hit], top_n: int = 5) -> tuple[list[Hit], bool]:
    """Return the best `top_n` hits and whether reranking really happened.

    After reranking, each hit's score is the reranker's relevance score.
    If the reranker is down we keep the fused order: worse results, not an error.
    """
    if not hits:
        return [], False

    # Give the reranker the title and section too, not just the chunk text.
    documents = ["\n".join(part for part in (h.title, h.section, h.content) if part) for h in hits]

    try:
        ranking = reranker.rerank(question, documents, min(top_n, len(hits)))
    except OpenRouterError as error:
        logger.warning("rerank failed, using fused order: %s", error)
        return hits[:top_n], False

    # ranking is [(position in `hits`, score), ...], best first
    return [replace(hits[position], score=score) for position, score in ranking], True
