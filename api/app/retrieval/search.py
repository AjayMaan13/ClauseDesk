"""The search the rest of the app uses: hybrid, then rerank."""

from dataclasses import dataclass

from app.retrieval.hybrid import Hit, hybrid
from app.retrieval.rerank import rerank

# If the best reranker score is below this, treat the question as not covered.
# On the gold set it refuses 1 of 35 answerable questions and catches 9 of 10
# unanswerable ones. 0.291 caught all 10 but refused 3, with a margin of only 0.004.
# Applies to reranker scores only, never to the fused fallback.
NOT_FOUND_BELOW = 0.15


@dataclass(frozen=True)
class SearchResult:
    hits: list[Hit]
    reranked: bool


def search(
    conn,
    question: str,
    role: str,
    embedder,
    reranker,
    top_n: int = 5,
    source: str | None = None,
) -> SearchResult:
    (query_vector,) = embedder.embed([question])
    candidates = hybrid(conn, question, query_vector, role, source=source)
    return SearchResult(*rerank(reranker, question, candidates, top_n))
