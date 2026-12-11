"""Compare keyword, vector, hybrid and reranked search on the gold questions.

    cd api && PYTHONPATH=. uv run --env-file ../.env python ../evals/run.py

Uses its own database, rebuilt from data/ each time, so results are repeatable.
Embeddings are cached there, so only the first run pays for them.
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from app.cache.embeddings import CachedEmbedder
from app.config import settings
from app.db import apply_schema, connect, ensure_database
from app.ingest import chunk as chunker
from app.ingest.cuad import load_contracts
from app.ingest.pipeline import Summary, ingest_document, ingest_path
from app.openrouter import (
    EMBEDDING_MODEL,
    RERANK_MODEL,
    OpenRouterEmbedder,
    OpenRouterError,
    OpenRouterReranker,
)
from app.retrieval.hybrid import hybrid, keyword, vector
from app.retrieval.rerank import rerank
from metrics import choose_threshold, recall_at, reciprocal_rank

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "evals" / "gold" / "questions.jsonl"
RESULTS = ROOT / "evals" / "results"
CUAD = ROOT / "data" / "cuad" / "CUAD_v1.json"
EVAL_DB = "clausedesk_eval"
METHODS = ["keyword", "vector", "hybrid", "rerank"]
DEPTH = 10  # results kept per question, for MRR@10
SCORED = {"vector", "rerank"}  # rank-fusion and ts_rank scores make poor cut-offs


class PlaceholderEmbedder:
    """For keyword-only runs, which store vectors but never search them."""

    model = "placeholder"
    calls = 0

    def embed(self, texts):
        return [[1.0] + [0.0] * 1535 for _ in texts]


def load_questions(path: Path = GOLD) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def check_gold(conn, questions) -> None:
    """A typo in the gold set would look like a search failure. Stop instead."""
    sections = {}  # (document, section) -> roles
    for path, section, roles in conn.execute(
        "SELECT d.source_path, c.section, d.allowed_roles"
        " FROM chunks c JOIN documents d ON d.id = c.document_id"
    ):
        sections[(Path(path).stem, section)] = set(roles)
    problems = []
    for question in questions:
        role = question["role"]
        for need in question.get("relevant", []):
            for option in need if isinstance(need, list) else [need]:
                key = (option["doc"], option["section"])
                if role not in sections.get(key, set()):
                    problems.append(f"{question['id']}: {key} missing or hidden from {role}")
        if forbidden := question.get("forbidden"):
            roles = [r for (doc, _), r in sections.items() if doc == forbidden]
            if not roles or any(role in r for r in roles):
                problems.append(f"{question['id']}: {forbidden} is not hidden from {role}")
    if problems:
        raise SystemExit("gold set does not match the documents:\n" + "\n".join(problems))


def _retrieve(conn, method, question, role, query_vector, reranker):
    if method == "keyword":
        return keyword(conn, question, role, DEPTH)
    if method == "vector":
        return vector(conn, query_vector, role, DEPTH)
    if method == "hybrid":
        return hybrid(conn, question, query_vector, role, DEPTH)
    candidates = hybrid(conn, question, query_vector, role)
    hits, reranked = rerank(reranker, question, candidates, DEPTH)
    if candidates and not reranked:
        # The app may fall back; an eval must not report fused results as reranked.
        raise OpenRouterError("reranking failed (see the warning above)")
    return hits


def evaluate(conn, questions, methods, embedder, reranker=None) -> dict:
    hidden = {
        (role, Path(path).stem)
        for path, roles in conn.execute("SELECT source_path, allowed_roles FROM documents")
        for role in ("procurement", "hr", "legal")
        if role not in roles
    }
    vectors = [None] * len(questions)
    if set(methods) - {"keyword"}:
        vectors = embedder.embed([q["question"] for q in questions])

    report = {}
    for method in methods:
        rows, leaks = [], 0
        for question, query_vector in zip(questions, vectors):
            hits = _retrieve(
                conn, method, question["question"], question["role"], query_vector, reranker
            )
            ranked = [(Path(hit.source_path).stem, hit.section) for hit in hits]
            leaks += sum((question["role"], doc) in hidden for doc, _ in ranked)
            row = {
                "id": question["id"],
                "kind": question["kind"],
                "top_score": float(hits[0].score) if hits else 0.0,
                "top": ranked[:5],
            }
            if question["kind"] == "answerable":
                row["recall@5"] = recall_at(ranked, question["relevant"])
                row["rr"] = reciprocal_rank(ranked, question["relevant"])
            rows.append(row)

        answerable = [r for r in rows if r["kind"] == "answerable"]
        unanswerable = [r["top_score"] for r in rows if r["kind"] == "unanswerable"]
        report[method] = {
            "recall@5": sum(r["recall@5"] for r in answerable) / len(answerable),
            "mrr@10": sum(r["rr"] for r in answerable) / len(answerable),
            "leaks": leaks,
            "questions": rows,
        }
        if method in SCORED and unanswerable:
            report[method]["not_found"] = choose_threshold(
                [r["top_score"] for r in answerable], unanswerable
            )
    return report


def _git(*args) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()


def _print(report, questions) -> None:
    text = {q["id"]: q["question"] for q in questions}
    print(f"\n{'method':<10}{'recall@5':>10}{'MRR@10':>9}{'leaks':>7}")
    for method, result in report.items():
        print(f"{method:<10}{result['recall@5']:>10.3f}{result['mrr@10']:>9.3f}{result['leaks']:>7}")
    for method, result in report.items():
        misses = [r for r in result["questions"] if r.get("recall@5", 1) < 1]
        print(f"\n{method}: {len(misses)} questions missing something from the top 5")
        for row in misses:
            first = " › ".join(str(part) for part in row["top"][0]) if row["top"] else "nothing"
            print(f"  {row['id']} {text[row['id']][:60]:<60} first: {first[:70]}")
    for method, result in report.items():
        if found := result.get("not_found"):
            print(
                f"\n{method}: 'not found' below {found['threshold']:.3f} keeps"
                f" {found['answerable_kept']:.0%} of answerable questions and catches"
                f" {found['unanswerable_caught']:.0%} of unanswerable ones"
                " (chosen on these same questions, so optimistic)"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evals/run.py")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--no-contracts", action="store_true", help="policies only")
    args = parser.parse_args(argv)

    needs_key = bool(set(args.methods) - {"keyword"})
    key = settings.openrouter_api_key.get_secret_value()
    if needs_key and not key:
        print("OPENROUTER_API_KEY is not set. Use --methods keyword.", file=sys.stderr)
        return 1
    if not args.no_contracts and not CUAD.is_file():
        print(f"{CUAD} is missing. Download it or use --no-contracts.", file=sys.stderr)
        return 1

    embedder = OpenRouterEmbedder(key) if needs_key else PlaceholderEmbedder()
    reranker = OpenRouterReranker(key) if "rerank" in args.methods else None
    questions = load_questions()

    settings.database_url = ensure_database(EVAL_DB)
    apply_schema()
    try:
        with connect() as conn:
            conn.autocommit = True
            conn.execute("DELETE FROM documents")  # embedding_cache is kept
            cached = CachedEmbedder(conn, embedder)
            summary = ingest_path(conn, ROOT / "data" / "policies", cached, Summary())
            if summary.failed:
                raise SystemExit("\n".join(summary.failed))
            if not args.no_contracts:
                for contract in load_contracts(CUAD, 20):
                    ingest_document(conn, contract.document, cached, summary)
            check_gold(conn, questions)
            report = evaluate(conn, questions, args.methods, cached, reranker)
    except OpenRouterError as error:
        print(f"stopped: {error}", file=sys.stderr)
        return 1

    _print(report, questions)

    now = datetime.now().astimezone()
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{now:%Y-%m-%d-%H%M%S}.json"
    path.write_text(
        json.dumps(
            {
                "run_at": now.isoformat(timespec="seconds"),
                "commit": _git("rev-parse", "--short", "HEAD"),
                "uncommitted_changes": bool(_git("status", "--porcelain", "api", "data", "evals/*.py", "evals/gold")),
                "embedding_model": EMBEDDING_MODEL if needs_key else None,
                "rerank_model": RERANK_MODEL if reranker else None,
                "chunker_version": chunker.VERSION,
                "documents": summary.ingested,
                "chunks": summary.chunks,
                "questions": len(questions),
                "methods": report,
            },
            indent=1,
        )
        + "\n"
    )
    print(f"\nsaved {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
