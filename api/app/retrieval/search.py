"""The search the rest of the app uses: hybrid, then rerank."""

from dataclasses import dataclass

from app.retrieval.hybrid import Hit, hybrid
from app.retrieval.rerank import rerank

# If the best reranker score is below this, treat the question as not covered.
# Chosen on the dev half of the gold set: it refuses 1 of 63 answerable questions
# and catches 5 of 10 unanswerable ones, as does any value from about 0.15 to 0.27.
# 0.299 balanced the two better (3 refused, 7 caught) but sat within 0.0005 of
# dev scores on both sides. Held-out results are in README §9.
# Applies to reranker scores only, never to the fused fallback.
NOT_FOUND_BELOW = 0.25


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
