"""Try the search from the terminal.

    python -m app.retrieval "Who approves a $40,000 purchase?" --role procurement
    python -m app.retrieval "..." --role hr --mode keyword     (needs no API key)
"""

import argparse
import sys

from app.cache.embeddings import CachedEmbedder
from app.config import settings
from app.db import connect
from app.openrouter import OpenRouterEmbedder, OpenRouterError, OpenRouterReranker
from app.retrieval.hybrid import hybrid, keyword, vector
from app.retrieval.search import search


def run_search(conn, args, key):
    """Returns (hits, note)."""
    if args.mode == "keyword":
        return keyword(conn, args.question, args.role, args.top), ""

    embedder = CachedEmbedder(conn, OpenRouterEmbedder(key))

    if args.mode == "rerank":
        result = search(conn, args.question, args.role, embedder, OpenRouterReranker(key), args.top)
        note = "" if result.reranked else "NOT reranked (see the warning above)"
        return result.hits, note

    (query_vector,) = embedder.embed([args.question])
    if args.mode == "vector":
        return vector(conn, query_vector, args.role, args.top), ""
    return hybrid(conn, args.question, query_vector, args.role, args.top), ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.retrieval")
    parser.add_argument("question")
    parser.add_argument("--role", required=True, choices=["procurement", "hr", "legal"])
    parser.add_argument("--mode", default="rerank", choices=["keyword", "vector", "hybrid", "rerank"])
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args(argv)

    key = settings.openrouter_api_key.get_secret_value()
    try:
        with connect() as conn:
            conn.autocommit = True  # so paid-for embeddings are kept
            hits, note = run_search(conn, args, key)
    except OpenRouterError as error:
        print(f"stopped: {error}", file=sys.stderr)
        return 1

    if note:
        print(note)
    if not hits:
        print("no results (has anything been ingested?)")
    for rank, hit in enumerate(hits, start=1):
        preview = " ".join(hit.content.split())[:90]
        print(f"{rank}. [c:{hit.chunk_id}] {hit.title} › {hit.section or '-'}\n   {preview}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
