"""Measure what each cache saves, with the real model: each one off, then on.

    cd api && PYTHONPATH=. uv run --env-file ../.env python ../evals/cache_measure.py

  A  embedding cache     the same 16 texts embedded twice
  B  answer cache        the same 6 questions asked twice (prompt cache off, to isolate it)
  C1 prompt cache        one contract reviewed with prompt caching off, then on, then on again
  C2 prompt cache        the same 6 questions with prompt caching off, then on

Every number is one run, not an average: cost and tokens are reliable, times
are noisy (the network and the model vary from run to run). It uses its own
database and costs a few cents.
"""

import json
import sys
import time
from datetime import datetime
from pathlib import Path

from app.agents.ask_graph import ask
from app.cache.embeddings import CachedEmbedder
from app.config import settings
from app.db import apply_schema, connect, ensure_database
from app.ingest.pipeline import ingest_path
from app.ingest.upload import ingest_upload
from app.openrouter import OpenRouterChat, OpenRouterEmbedder, OpenRouterReranker
from app.review import service
from app.review.graph import setup_checkpointer
from app.review.rules import load_rules

HERE = Path(__file__).parent
ROOT = HERE.parent
RESULTS = HERE / "results"
DATABASE = "clausedesk_cache_eval"
CONTRACT = "12-many-problems"
QUESTIONS = 6


def seconds_since(start: float) -> float:
    return round(time.perf_counter() - start, 2)


def ask_all(conn, questions, chat, embedder, reranker) -> dict:
    """Ask each question; add up what the model calls cost."""
    start = time.perf_counter()
    cost = prompt = cached = calls = hits = 0
    for q in questions:
        result = ask(conn, q["question"], q["role"], chat, embedder, reranker)
        models = [e for e in result.trace if e["type"] == "model"]
        calls += len(models)
        cost += sum(e["cost"] or 0 for e in models)
        prompt += sum(e["prompt_tokens"] or 0 for e in models)
        cached += sum(e["cached_tokens"] or 0 for e in models)
        hits += result.cached
    return {"seconds": seconds_since(start), "model_calls": calls, "cost_usd": round(cost, 6),
            "prompt_tokens": prompt, "cached_tokens": cached, "answer_cache_hits": hits}


def review_once(conn, document_id, chat, embedder, reranker) -> dict:
    start = time.perf_counter()
    review_id = service.start_review(conn, document_id, "legal", "lee", chat)
    service.run_review(conn, review_id, "legal", chat, embedder, reranker)
    detail = conn.execute(
        "SELECT detail FROM audit_events WHERE action = 'review_ready'"
        " AND (detail->>'review_id')::int = %s", (review_id,)
    ).fetchone()[0]
    return {"seconds": seconds_since(start), "cost_usd": detail["cost_usd"],
            "prompt_tokens": detail["prompt_tokens"], "cached_tokens": detail["cached_tokens"]}


def main() -> int:
    key = settings.openrouter_api_key.get_secret_value()
    if not key:
        print("OPENROUTER_API_KEY is not set.", file=sys.stderr)
        return 1
    reranker = OpenRouterReranker(key)
    settings.database_url = ensure_database(DATABASE)
    apply_schema()
    setup_checkpointer()

    questions = [q for q in map(json.loads, (HERE / "gold" / "questions.jsonl").read_text().splitlines())
                 if q["kind"] == "answerable" and q["group"] == "policy"][:QUESTIONS]
    out: dict = {}

    with connect() as conn:
        conn.autocommit = True
        conn.execute("TRUNCATE documents, embedding_cache, answer_cache, audit_events RESTART IDENTITY CASCADE")
        conn.execute("TRUNCATE checkpoints, checkpoint_blobs, checkpoint_writes")
        raw_embedder = OpenRouterEmbedder(key)
        embedder = CachedEmbedder(conn, raw_embedder)
        ingest_path(conn, ROOT / "data" / "policies", embedder)
        document_id = ingest_upload(conn, f"{CONTRACT}.txt",
                                    (HERE / "review" / "contracts" / f"{CONTRACT}.txt").read_bytes(), embedder)

        # A. embedding cache: 10 rule searches + 6 questions, twice
        texts = [rule.query for rule in load_rules()] + [q["question"] for q in questions]
        conn.execute("TRUNCATE embedding_cache")
        rows = {}
        for label in ("cache_empty", "cache_full"):
            before, start = raw_embedder.calls, time.perf_counter()
            CachedEmbedder(conn, raw_embedder).embed(texts)
            rows[label] = {"texts": len(texts), "embedding_requests": raw_embedder.calls - before,
                           "seconds": seconds_since(start)}
        out["A_embedding_cache"] = rows
        print("A", rows)

        # B. answer cache (prompt caching off so only the answer cache differs)
        plain = OpenRouterChat(key, cache_prompts=False)
        conn.execute("TRUNCATE answer_cache")
        out["B_answer_cache"] = {
            "cache_empty": ask_all(conn, questions, plain, embedder, reranker),
            "cache_full": ask_all(conn, questions, plain, embedder, reranker),
        }
        print("B", out["B_answer_cache"])

        # C1. prompt cache on one contract review
        out["C1_prompt_cache_review"] = {
            "off": review_once(conn, document_id, OpenRouterChat(key, cache_prompts=False), embedder, reranker),
            "on_first_time": review_once(conn, document_id, OpenRouterChat(key), embedder, reranker),
            "on_again": review_once(conn, document_id, OpenRouterChat(key), embedder, reranker),
        }
        print("C1", out["C1_prompt_cache_review"])

        # C2. prompt cache on Ask (the answer cache is emptied before each arm)
        arms = {}
        for label, chat in (("off", OpenRouterChat(key, cache_prompts=False)), ("on", OpenRouterChat(key))):
            conn.execute("TRUNCATE answer_cache")
            arms[label] = ask_all(conn, questions, chat, embedder, reranker)
        out["C2_prompt_cache_ask"] = arms
        print("C2", arms)

    now = datetime.now().astimezone()
    path = RESULTS / f"{now:%Y-%m-%d-%H%M%S}-caching.json"
    path.write_text(json.dumps({"run_at": now.isoformat(timespec="seconds"), "model": plain.model,
                                "questions": len(questions), "contract": CONTRACT, **out}, indent=1) + "\n")
    print(f"saved {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
