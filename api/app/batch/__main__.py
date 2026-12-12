"""Run a bulk review from the terminal.

    python -m app.batch submit 12 13 14 --role legal     review documents 12, 13, 14 as one batch
    python -m app.batch refresh 1 --role legal           check on batch 1; finish it if OpenRouter is done
    python -m app.batch refresh 1 --role legal --wait    keep checking once a minute
    python -m app.batch show 1                           where is it?

Only public or synthetic documents are accepted. Finished reviews wait in the
approval queue; decide them with `python -m app.review decide ...`.
"""

import argparse
import sys
import time

from app.batch import jobs
from app.cache.embeddings import CachedEmbedder
from app.config import settings
from app.db import apply_schema, connect
from app.openrouter import (
    OpenRouterBatch,
    OpenRouterChat,
    OpenRouterEmbedder,
    OpenRouterError,
    OpenRouterReranker,
)
from app.review import service
from app.review.graph import setup_checkpointer

USERS = {"legal": "lee", "procurement": "priya"}  # a stand-in user for each role
POLL_SECONDS = 60  # OpenRouter asks for about one check a minute


def show(info: dict) -> None:
    print(f"batch {info['id']}: {info['status']}  questions: {info['requests']}")
    if info["error"]:
        print(f"  error: {info['error']}")
    for review in info["reviews"]:
        print(f"  review {review['id']}: {review['status']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.batch")
    sub = parser.add_subparsers(dest="command", required=True)
    start = sub.add_parser("submit")
    start.add_argument("document_ids", type=int, nargs="+")
    start.add_argument("--role", required=True, choices=sorted(service.REVIEW_ROLES))
    check = sub.add_parser("refresh")
    check.add_argument("batch_id", type=int)
    check.add_argument("--role", required=True, choices=sorted(service.REVIEW_ROLES))
    check.add_argument("--wait", action="store_true")
    sub.add_parser("show").add_argument("batch_id", type=int)
    args = parser.parse_args(argv)

    key = settings.openrouter_api_key.get_secret_value()
    chat, reranker, batch = OpenRouterChat(key), OpenRouterReranker(key), OpenRouterBatch(key)
    apply_schema()
    setup_checkpointer()

    try:
        with connect() as conn:
            conn.autocommit = True
            embedder = CachedEmbedder(conn, OpenRouterEmbedder(key))

            if args.command == "submit":
                job_id, _ = jobs.prepare(conn, args.document_ids, args.role, USERS[args.role], chat)
                jobs.submit(conn, job_id, batch, chat, embedder, reranker)
            elif args.command == "refresh":
                job_id = args.batch_id
                while True:
                    status = jobs.refresh(conn, job_id, batch, chat, embedder, reranker)
                    if status != "submitted" or not args.wait:
                        break
                    time.sleep(POLL_SECONDS)
            else:
                job_id = args.batch_id

            info = jobs.describe(conn, job_id)
    except (OpenRouterError, jobs.BatchRefused, service.ReviewNotFound) as error:
        print(f"stopped: {error}", file=sys.stderr)
        return 1

    if info is None:
        print("no such batch", file=sys.stderr)
        return 1
    show(info)
    return 0


if __name__ == "__main__":
    sys.exit(main())
