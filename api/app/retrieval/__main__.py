"""Debug search: python -m app.retrieval "question" --role procurement [--mode keyword]"""

import argparse
import sys

from app.cache.embeddings import CachedEmbedder
from app.config import settings
from app.db import connect
from app.openrouter import OpenRouterEmbedder, OpenRouterError, OpenRouterReranker
from app.retrieval.hybrid import hybrid, keyword, vector
from app.retrieval.search import search


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.retrieval")
    parser.add_argument("question")
    parser.add_argument("--role", required=True, choices=["procurement", "hr", "legal"])
    parser.add_argument(
        "--mode", default="rerank", choices=["keyword", "vector", "hybrid", "rerank"]
    )
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args(argv)

    key = settings.openrouter_api_key.get_secret_value()
    note = ""
    try:
        with connect() as conn:
            conn.autocommit = True
            embedder = CachedEmbedder(conn, OpenRouterEmbedder(key))
            if args.mode == "keyword":  # works without an API key
                hits = keyword(conn, args.question, args.role, args.top)
            elif args.mode == "rerank":
                result = search(
                    conn, args.question, args.role, embedder, OpenRouterReranker(key), args.top
                )
                hits = result.hits
                note = "" if result.reranked else "NOT reranked (see the warning above)"
            else:
                (query_vector,) = embedder.embed([args.question])
                if args.mode == "vector":
                    hits = vector(conn, query_vector, args.role, args.top)
                else:
                    hits = hybrid(conn, args.question, query_vector, args.role, args.top)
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
