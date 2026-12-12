"""The search the rest of the app uses: hybrid search, then rerank.

    question -> embed it -> keyword + vector search -> fuse (top 20)
             -> reranker picks the best 5
"""

from dataclasses import dataclass

from app.retrieval.hybrid import Hit, hybrid
from app.retrieval.rerank import rerank

# If the reranker's best score is below this, the question is treated as "not
# in the documents". Picked on the dev half of the gold questions: it wrongly
# refuses 1 of 63 answerable questions and catches 5 of 10 unanswerable ones.
# It only makes sense for reranker scores, never for the fused fallback scores.
NOT_FOUND_BELOW = 0.25


@dataclass(frozen=True)
class SearchResult:
    hits: list[Hit]
    reranked: bool  # False if the reranker failed and we fell back to fused order


def search(
    conn,
    question: str,
    role: str,
    embedder,
    reranker,
    top_n: int = 5,
    source: str | None = None,
    document_id: int | None = None,
) -> SearchResult:
    """Pass document_id to search inside one document only (used by contract review)."""
    (query_vector,) = embedder.embed([question])
    candidates = hybrid(conn, question, query_vector, role, source=source, document_id=document_id)
    best, reranked = rerank(reranker, question, candidates, top_n)
    return SearchResult(best, reranked)
