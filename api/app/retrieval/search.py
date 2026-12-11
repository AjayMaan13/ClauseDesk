"""The search the rest of the app uses: hybrid, then rerank."""

from dataclasses import dataclass

from app.retrieval.hybrid import Hit, hybrid
from app.retrieval.rerank import rerank


@dataclass(frozen=True)
class SearchResult:
    hits: list[Hit]
    reranked: bool


def search(conn, question: str, role: str, embedder, reranker, top_n: int = 5) -> SearchResult:
    (query_vector,) = embedder.embed([question])
    candidates = hybrid(conn, question, query_vector, role)
    return SearchResult(*rerank(reranker, question, candidates, top_n))
