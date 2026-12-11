"""python -m app.ingest <folder or file>... [--cuad CUAD_v1.json --limit 20]"""

import argparse
import sys
from pathlib import Path

from app.cache.embeddings import CachedEmbedder
from app.config import settings
from app.db import apply_schema, connect
from app.ingest.cuad import load_contracts
from app.ingest.pipeline import Summary, ingest_document, ingest_path
from app.openrouter import OpenRouterEmbedder, OpenRouterError


def main(argv: list[str] | None = None, embedder=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.ingest")
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--cuad", type=Path, help="path to CUAD_v1.json")
    parser.add_argument("--limit", type=int, default=20, help="CUAD contracts to load")
    args = parser.parse_args(argv)
    if not args.paths and not args.cuad:
        parser.error("give at least one path or --cuad")

    embedder = embedder or OpenRouterEmbedder(settings.openrouter_api_key.get_secret_value())
    apply_schema()
    summary = Summary()
    with connect() as conn:
        conn.autocommit = True
        cached = CachedEmbedder(conn, embedder)
        try:
            for path in args.paths:
                ingest_path(conn, path, cached, summary)
            if args.cuad:
                for contract in load_contracts(args.cuad, args.limit):
                    ingest_document(conn, contract.document, cached, summary)
        except OpenRouterError as error:
            print(f"stopped: {error}", file=sys.stderr)
            return 1

    for failure in summary.failed:
        print(f"failed: {failure}", file=sys.stderr)
    print(
        f"files ingested: {summary.ingested}, unchanged: {summary.skipped},"
        f" failed: {len(summary.failed)}\n"
        f"chunks stored: {summary.chunks}, cache hits: {cached.hits},"
        f" API calls: {embedder.calls}"
    )
    return 1 if summary.failed else 0


if __name__ == "__main__":
    sys.exit(main())
