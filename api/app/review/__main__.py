"""Try a contract review from the terminal.

    python -m app.review run contract.txt --role legal            upload + review, then pause
    python -m app.review show 3 --role legal                      look at a review
    python -m app.review decide 3 approve --role legal --user lee
    python -m app.review decide 3 reject --reason "Cap too low" --role legal --user lee
"""

import argparse
import sys
from pathlib import Path

from app.cache.embeddings import CachedEmbedder
from app.config import settings
from app.db import apply_schema, connect
from app.ingest.parse import IngestError
from app.ingest.upload import ingest_upload
from app.openrouter import OpenRouterChat, OpenRouterEmbedder, OpenRouterError, OpenRouterReranker
from app.review import service, store
from app.review.graph import setup_checkpointer
from app.review.schemas import Decision

USERS = {"legal": "lee", "procurement": "priya"}  # a stand-in user for each role


def print_review(review: dict) -> None:
    print(f"\nreview {review['id']}: {review['document']['title']}  [{review['status']}]")
    for f in review["findings"]:
        mark = "FLAG" if f["flagged"] else "ok  "
        print(f"  {mark} {f['rule_id']:<6} {f['verdict']:<9} {f['severity']:<7} {f['explanation']}")
    if review["error"]:
        print(f"error: {review['error']}")
    if review["draft"]:
        print(f"\ndraft reply:\n{review['draft']}")
    if review["approval"]:
        a = review["approval"]
        print(f"\n{a['decision']} by {a['user']}: {a['reason'] or ''}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.review")
    parser.add_argument("--role", required=True, choices=sorted(service.REVIEW_ROLES))
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("run").add_argument("file", type=Path)
    sub.add_parser("show").add_argument("review_id", type=int)
    decide = sub.add_parser("decide")
    decide.add_argument("review_id", type=int)
    decide.add_argument("decision", choices=["approve", "edit", "reject"])
    decide.add_argument("--reason")
    decide.add_argument("--edited-draft")
    args = parser.parse_args(argv)

    key = settings.openrouter_api_key.get_secret_value()
    chat, reranker = OpenRouterChat(key), OpenRouterReranker(key)
    user = USERS[args.role]
    apply_schema()  # the review tables
    setup_checkpointer()  # the tables that hold paused reviews

    try:
        with connect() as conn:
            conn.autocommit = True
            embedder = CachedEmbedder(conn, OpenRouterEmbedder(key))

            if args.command == "run":
                document_id = ingest_upload(conn, args.file.name, args.file.read_bytes(), embedder)
                review_id = service.start_review(conn, document_id, args.role, user, chat)
                service.run_review(conn, review_id, args.role, chat, embedder, reranker)
            elif args.command == "decide":
                review_id = args.review_id
                decision = Decision(
                    decision=args.decision,
                    user=user,
                    reason=args.reason,
                    edited_draft=args.edited_draft,
                )
                service.decide_review(conn, review_id, args.role, decision, chat, embedder, reranker)
            else:
                review_id = args.review_id

            review = store.get_review(conn, review_id, args.role)
    except (OpenRouterError, IngestError, service.ReviewStateError, service.ReviewNotFound) as error:
        print(f"stopped: {error}", file=sys.stderr)
        return 1

    if review is None:
        print("no such review", file=sys.stderr)
        return 1
    print_review(review)
    return 0


if __name__ == "__main__":
    sys.exit(main())
