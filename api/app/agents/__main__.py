"""Try the agent from the terminal.

    python -m app.agents "Can I buy a $40k tool with one quote?" --role procurement

Prints each tool step, the answer, its sources and what it cost.
"""

import argparse
import json
import sys

from app.agents.ask_graph import ask
from app.cache.embeddings import CachedEmbedder
from app.config import settings
from app.db import connect
from app.openrouter import (
    OpenRouterChat,
    OpenRouterEmbedder,
    OpenRouterError,
    OpenRouterReranker,
)
from app.retrieval.hybrid import get_chunk


def print_result(result, sources) -> None:
    for number, step in enumerate(result.tool_steps, start=1):
        outcome = step["error"] or f"{len(step['chunk_ids'])} chunks"
        print(f"step {number}: {step['tool']} {json.dumps(step['arguments'])} -> {outcome}")

    print(f"\n[{result.status}] {result.answer}")
    if result.reason:
        print(f"reason: {result.reason}")
    for source in sources:
        print(f"  [c:{source.chunk_id}] {source.title} › {source.section or '-'}")

    calls = [entry for entry in result.trace if entry["type"] == "model"]
    print(
        f"\nmodel calls: {len(calls)},"
        f" tokens in/out: {sum(e['prompt_tokens'] or 0 for e in calls)}"
        f"/{sum(e['completion_tokens'] or 0 for e in calls)},"
        f" chat cost: ${sum(e['cost'] or 0 for e in calls):.5f},"
        f" model time: {sum(e['ms'] for e in calls)} ms"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.agents")
    parser.add_argument("question")
    parser.add_argument("--role", required=True, choices=["procurement", "hr", "legal"])
    args = parser.parse_args(argv)

    key = settings.openrouter_api_key.get_secret_value()
    try:
        with connect() as conn:
            conn.autocommit = True
            result = ask(
                conn,
                args.question,
                args.role,
                OpenRouterChat(key),
                CachedEmbedder(conn, OpenRouterEmbedder(key)),
                OpenRouterReranker(key),
            )
            sources = [get_chunk(conn, i, args.role) for i in result.citations]
    except OpenRouterError as error:
        print(f"stopped: {error}", file=sys.stderr)
        return 1

    print_result(result, sources)
    return 0


if __name__ == "__main__":
    sys.exit(main())
