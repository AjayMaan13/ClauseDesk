"""Run the real model over the test contracts and compare its flags with the planted ones.

    cd api && PYTHONPATH=. uv run --env-file ../.env python ../evals/review/run.py

For each contract in evals/review/contracts/ the review runs up to the pause for
approval. The flagged rule ids are then compared with evals/review/expected.json.

  precision  of the rules the review flagged, how many should have been flagged?
  recall     of the rules that should be flagged, how many did it flag?

It uses its own database, so your real data is untouched. Costs a few cents.
"""

import json
import sys
import time
from datetime import datetime
from pathlib import Path

from app.cache.embeddings import CachedEmbedder
from app.config import settings
from app.db import apply_schema, connect, ensure_database
from app.ingest.upload import ingest_upload
from app.openrouter import OpenRouterChat, OpenRouterEmbedder, OpenRouterReranker
from app.review import service, store
from app.review.graph import REVIEW_PROMPT_VERSION, setup_checkpointer

HERE = Path(__file__).parent
RESULTS = HERE.parent / "results"
DATABASE = "clausedesk_review_eval"


def main() -> int:
    key = settings.openrouter_api_key.get_secret_value()
    if not key:
        print("OPENROUTER_API_KEY is not set.", file=sys.stderr)
        return 1

    expected = json.loads((HERE / "expected.json").read_text())
    chat, reranker = OpenRouterChat(key), OpenRouterReranker(key)

    settings.database_url = ensure_database(DATABASE)
    apply_schema()
    setup_checkpointer()

    rows = []
    with connect() as conn:
        conn.autocommit = True
        conn.execute("TRUNCATE documents, audit_events RESTART IDENTITY CASCADE")
        conn.execute("TRUNCATE checkpoints, checkpoint_blobs, checkpoint_writes")
        embedder = CachedEmbedder(conn, OpenRouterEmbedder(key))

        for name, should_flag in expected.items():
            start = time.perf_counter()
            data = (HERE / "contracts" / f"{name}.txt").read_bytes()
            document_id = ingest_upload(conn, f"{name}.txt", data, embedder)
            review_id = service.start_review(conn, document_id, "legal", "lee", chat)
            service.run_review(conn, review_id, "legal", chat, embedder, reranker)

            review = store.get_review(conn, review_id, "legal")
            flagged = sorted(f["rule_id"] for f in review["findings"] if f["flagged"])
            cost = conn.execute(
                "SELECT (detail->>'cost_usd')::float FROM audit_events"
                " WHERE action = 'review_ready' AND (detail->>'review_id')::int = %s",
                (review_id,),
            ).fetchone()
            rows.append(
                {
                    "contract": name,
                    "status": review["status"],
                    "expected": should_flag,
                    "flagged": flagged,
                    "wrongly_flagged": sorted(set(flagged) - set(should_flag)),
                    "missed": sorted(set(should_flag) - set(flagged)),
                    "seconds": round(time.perf_counter() - start, 1),
                    "cost_usd": cost[0] if cost else None,
                    "explanations": {
                        f["rule_id"]: f["explanation"] for f in review["findings"] if f["flagged"]
                    },
                }
            )
            row = rows[-1]
            print(
                f"{name:<32} {row['status']:<18} {row['seconds']:>5}s"
                f"  wrongly flagged: {row['wrongly_flagged'] or '-'}  missed: {row['missed'] or '-'}"
            )

    true_flags = sum(len(r["expected"]) - len(r["missed"]) for r in rows)
    all_flags = sum(len(r["flagged"]) for r in rows)
    all_expected = sum(len(r["expected"]) for r in rows)
    summary = {
        "contracts": len(rows),
        "exact": sum(not r["wrongly_flagged"] and not r["missed"] for r in rows),
        "precision": round(true_flags / all_flags, 3) if all_flags else None,
        "recall": round(true_flags / all_expected, 3) if all_expected else None,
        "all_reached_approval": all(r["status"] == "awaiting_approval" for r in rows),
        "total_cost_usd": round(sum(r["cost_usd"] or 0 for r in rows), 5),
        "model": chat.model,
        "prompt_version": REVIEW_PROMPT_VERSION,
    }
    print(f"\n{summary}")

    now = datetime.now().astimezone()
    path = RESULTS / f"{now:%Y-%m-%d-%H%M%S}-review.json"
    path.write_text(json.dumps({"run_at": now.isoformat(timespec="seconds"), **summary, "rows": rows}, indent=1) + "\n")
    print(f"saved {path.relative_to(HERE.parents[1])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
