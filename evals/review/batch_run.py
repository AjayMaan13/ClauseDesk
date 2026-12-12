"""Send the 20 test contracts through the batch service, then collect the results later.

    cd api && PYTHONPATH=. uv run --env-file ../.env python ../evals/review/batch_run.py submit
    cd api && PYTHONPATH=. uv run --env-file ../.env python ../evals/review/batch_run.py collect

Batch answers can take up to 24 hours (the first probe took about 15 minutes), so
this is two steps. `submit` stores the contracts and sends the batch; `collect`
checks on it (as often as you like), and once OpenRouter is done it finishes the
reviews, compares the flags with evals/review/expected.json and saves a result file.

It uses its own database, so your real data is untouched. All 20 contracts are
synthetic: batch data stays at OpenRouter for 30 days.
"""

import json
import sys
import time
from datetime import datetime
from pathlib import Path

from app.batch import jobs
from app.cache.embeddings import CachedEmbedder
from app.config import settings
from app.db import apply_schema, connect, ensure_database
from app.ingest.upload import ingest_upload
from app.openrouter import OpenRouterBatch, OpenRouterChat, OpenRouterEmbedder, OpenRouterReranker
from app.review import store
from app.review.graph import setup_checkpointer

HERE = Path(__file__).parent
RESULTS = HERE.parent / "results"
STATE = RESULTS / "batch-state.json"  # which batch is running; committed so a later session can collect
DATABASE = "clausedesk_batch_eval"
ROLE, USER = "legal", "lee"


def submit(key: str) -> int:
    expected = json.loads((HERE / "expected.json").read_text())
    chat, reranker, batch = OpenRouterChat(key), OpenRouterReranker(key), OpenRouterBatch(key)

    settings.database_url = ensure_database(DATABASE)
    apply_schema()
    setup_checkpointer()
    with connect() as conn:
        conn.autocommit = True
        conn.execute("TRUNCATE documents, batch_jobs, audit_events RESTART IDENTITY CASCADE")
        conn.execute("TRUNCATE checkpoints, checkpoint_blobs, checkpoint_writes")
        embedder = CachedEmbedder(conn, OpenRouterEmbedder(key))

        document_ids = {}
        for name in expected:
            data = (HERE / "contracts" / f"{name}.txt").read_bytes()
            document_ids[name] = ingest_upload(conn, f"{name}.txt", data, embedder, synthetic=True)

        started = time.perf_counter()
        job_id, review_ids = jobs.prepare(conn, list(document_ids.values()), ROLE, USER, chat)
        jobs.submit(conn, job_id, batch, chat, embedder, reranker)
        status = jobs.describe(conn, job_id)
        print(f"batch {job_id}: {status['status']}, {sum(status['requests'].values())} questions"
              f" for {len(review_ids)} contracts, prepared in {time.perf_counter() - started:.0f}s")
        if status["status"] != "submitted":
            print(f"not submitted: {status['error']}", file=sys.stderr)
            return 1

    RESULTS.mkdir(exist_ok=True)
    STATE.write_text(json.dumps({
        "job_id": job_id,
        "database": DATABASE,
        "submitted_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "review_ids": dict(zip(expected, review_ids)),
    }, indent=1) + "\n")
    print(f"saved {STATE.relative_to(HERE.parents[1])}. Run `collect` later.")
    return 0


def collect(key: str) -> int:
    state = json.loads(STATE.read_text())
    expected = json.loads((HERE / "expected.json").read_text())
    chat, reranker, batch = OpenRouterChat(key), OpenRouterReranker(key), OpenRouterBatch(key)

    settings.database_url = ensure_database(state["database"])
    apply_schema()
    with connect() as conn:
        conn.autocommit = True
        embedder = CachedEmbedder(conn, OpenRouterEmbedder(key))
        status = jobs.refresh(conn, state["job_id"], batch, chat, embedder, reranker)
        info = jobs.describe(conn, state["job_id"])
        print(f"batch {state['job_id']}: {status}  questions: {info['requests']}")
        if status != "finished":
            print("not finished yet; run `collect` again later")
            return 0

        rows = []
        for name, review_id in state["review_ids"].items():
            review = store.get_review(conn, review_id, ROLE)
            flagged = sorted(f["rule_id"] for f in review["findings"] if f["flagged"])
            cost = conn.execute(
                "SELECT (detail->>'cost_usd')::float FROM audit_events"
                " WHERE action = 'review_ready' AND (detail->>'review_id')::int = %s", (review_id,)
            ).fetchone()
            rows.append({
                "contract": name,
                "status": review["status"],
                "expected": expected[name],
                "flagged": flagged,
                "wrongly_flagged": sorted(set(flagged) - set(expected[name])),
                "missed": sorted(set(expected[name]) - set(flagged)),
                "cost_usd": cost[0] if cost else None,
            })
        retried = conn.execute(
            "SELECT count(*) FROM batch_requests WHERE batch_job_id = %s AND retried", (state["job_id"],)
        ).fetchone()[0]
        job = conn.execute(
            "SELECT created_at, finished_at FROM batch_jobs WHERE id = %s", (state["job_id"],)
        ).fetchone()

    true_flags = sum(len(r["expected"]) - len(r["missed"]) for r in rows)
    all_flags = sum(len(r["flagged"]) for r in rows)
    all_expected = sum(len(r["expected"]) for r in rows)
    new_ones = [r for r in rows if int(r["contract"][:2]) > 12]  # the 8 the prompt never saw
    summary = {
        "contracts": len(rows),
        "exact": sum(not r["wrongly_flagged"] and not r["missed"] for r in rows),
        "exact_among_the_8_new": sum(not r["wrongly_flagged"] and not r["missed"] for r in new_ones),
        "precision": round(true_flags / all_flags, 3) if all_flags else None,
        "recall": round(true_flags / all_expected, 3) if all_expected else None,
        "all_reached_approval": all(r["status"] == "awaiting_approval" for r in rows),
        "questions_asked_again": retried,
        "total_cost_usd": round(sum(r["cost_usd"] or 0 for r in rows), 5),
        "minutes_from_prepare_to_collected": round((job[1] - job[0]).total_seconds() / 60, 1),
        "model": chat.model,
        "batch_id": info["openrouter_id"],
    }
    print(summary)
    now = datetime.now().astimezone()
    path = RESULTS / f"{now:%Y-%m-%d-%H%M%S}-batch.json"
    path.write_text(json.dumps({"run_at": now.isoformat(timespec="seconds"), **summary, "rows": rows}, indent=1) + "\n")
    print(f"saved {path.relative_to(HERE.parents[1])}")
    return 0


if __name__ == "__main__":
    key = settings.openrouter_api_key.get_secret_value()
    if not key or sys.argv[1:] not in (["submit"], ["collect"]):
        print("usage: batch_run.py submit | collect   (and OPENROUTER_API_KEY must be set)", file=sys.stderr)
        sys.exit(1)
    sys.exit(submit(key) if sys.argv[1] == "submit" else collect(key))
