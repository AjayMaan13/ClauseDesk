"""Compare keyword, vector, hybrid and reranked search on the gold questions.

    cd api && PYTHONPATH=. uv run --env-file ../.env python ../evals/run.py

Uses its own database, rebuilt from data/ each time, so results are repeatable.
Embeddings and rerank scores are cached there, so a repeat run costs nothing.
Tune with --split dev, so the held-out questions stay unseen.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from psycopg.types.json import Jsonb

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
from app.retrieval.search import NOT_FOUND_BELOW
from metrics import choose_threshold, matches, recall_at, reciprocal_rank, threshold_rates

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "evals" / "gold" / "questions.jsonl"
MINE = ROOT / "evals" / "gold" / "my_questions.jsonl"  # the author's own questions
RESULTS = ROOT / "evals" / "results"
CUAD = ROOT / "data" / "cuad" / "CUAD_v1.json"
CONTRACTS = 200  # the first N in CUAD; most are only distractors
EVAL_DB = "clausedesk_eval"
METHODS = ["keyword", "vector", "hybrid", "rerank"]
GROUPS = ["policy", "contract", "exact", "mine"]
SPLITS = ["dev", "test"]  # "test" is the held-out half
DEPTH = 10  # results kept per question, for MRR@10
SCORED = {"vector", "rerank"}  # rank-fusion and ts_rank scores make poor cut-offs


class PlaceholderEmbedder:
    """For keyword-only runs, which store vectors but never search them."""

    model = "placeholder"
    calls = 0

    def embed(self, texts):
        return [[1.0] + [0.0] * 1535 for _ in texts]


class CachedReranker:
    """Never pay twice to rerank the same candidates for the same question."""

    def __init__(self, conn, reranker):
        self._conn = conn
        self._reranker = reranker
        self.model = reranker.model
        conn.execute(
            "CREATE TABLE IF NOT EXISTS rerank_cache (key text PRIMARY KEY, result jsonb NOT NULL)"
        )

    def rerank(self, query, documents, top_n):
        material = json.dumps([self.model, query, documents, top_n])
        key = hashlib.sha256(material.encode("utf-8")).hexdigest()
        if row := self._conn.execute(
            "SELECT result FROM rerank_cache WHERE key = %s", (key,)
        ).fetchone():
            return [tuple(item) for item in row[0]]
        result = self._reranker.rerank(query, documents, top_n)
        self._conn.execute(
            "INSERT INTO rerank_cache VALUES (%s, %s) ON CONFLICT DO NOTHING",
            (key, Jsonb(result)),
        )
        return result


def load_questions(*paths: Path) -> list[dict]:
    """One JSON object per line; blank lines and # comments are skipped."""
    questions = []
    for path in paths or (GOLD, MINE):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            defaults = {"group": "mine", "split": "test", "kind": "answerable"}
            question = {**defaults, **json.loads(line)}
            if question["group"] not in GROUPS or question["split"] not in SPLITS:
                raise SystemExit(f"{question['id']}: unknown group or split")
            if question["kind"] == "answerable" and not question.get("relevant"):
                raise SystemExit(f"{question['id']}: an answerable question needs 'relevant'")
            questions.append(question)
    ids = [question["id"] for question in questions]
    if repeated := sorted({i for i in ids if ids.count(i) > 1}):
        raise SystemExit(f"repeated question ids: {repeated}")
    return questions


def _options(question):
    for need in question.get("relevant", []):
        yield from need if isinstance(need, list) else [need]


def policy_only(questions) -> list[dict]:
    """The questions that can be asked when no contracts are loaded."""
    policies = {path.stem for path in (ROOT / "data" / "policies").glob("*.md")}
    return [
        question
        for question in questions
        if question.get("forbidden", "leave-policy") in policies
        and not any("contract" in option for option in _options(question))
    ]


def resolve(questions, contracts) -> list[dict]:
    """Turn {contract, category | term} into the text a result must contain.

    Category spans are CUAD's expert labels, read from the dataset at run time.
    """
    by_title = {contract.document.metadata.title: contract for contract in contracts}

    def one(question_id, option):
        if "contract" not in option:
            return option
        contract = by_title.get(option["contract"])
        if contract is None:
            raise SystemExit(f"{question_id}: no such contract: {option['contract']}")
        if "term" in option:
            return {"doc": option["contract"], "spans": [option["term"]], "unique": True}
        spans = [span.text for span in contract.clauses.get(option["category"], [])]
        if not spans:
            raise SystemExit(f"{question_id}: CUAD has no {option['category']} label there")
        return {"doc": option["contract"], "spans": spans}

    resolved = []
    for question in questions:
        if "relevant" in question:
            relevant = [
                [one(question["id"], o) for o in need]
                if isinstance(need, list)
                else one(question["id"], need)
                for need in question["relevant"]
            ]
            question = {**question, "relevant": relevant}
        resolved.append(question)
    return resolved


def doc_key(source_path: str) -> str:
    """How the gold set names a document. CUAD titles contain dots, so no .stem there."""
    if source_path.startswith("cuad/"):
        return source_path.removeprefix("cuad/")
    return Path(source_path).stem


def check_gold(conn, questions) -> None:
    """A typo in the gold set would look like a search failure. Stop instead."""
    chunks: dict[str, list] = {}  # document -> [(doc, section, content)]
    roles: dict[str, set] = {}
    for path, section, content, allowed in conn.execute(
        "SELECT d.source_path, c.section, c.content, d.allowed_roles"
        " FROM chunks c JOIN documents d ON d.id = c.document_id"
    ):
        doc = doc_key(path)
        chunks.setdefault(doc, []).append((doc, section, content))
        roles[doc] = set(allowed)

    problems = []
    for question in questions:
        role = question["role"]
        for option in _options(question):
            doc = option["doc"]
            found = any(matches(chunk, option) for chunk in chunks.get(doc, []))
            if not found or role not in roles[doc]:
                what = option.get("section") or option.get("spans", [""])[0][:60]
                problems.append(f"{question['id']}: {doc} / {what!r} missing or hidden from {role}")
            if option.get("unique"):
                others = [
                    other
                    for other, rows in chunks.items()
                    if other != doc
                    and any(matches((doc, s, c), option) for _, s, c in rows)
                ]
                if others:
                    problems.append(f"{question['id']}: {option['spans'][0]!r} is also in {others[:3]}")
        if forbidden := question.get("forbidden"):
            if forbidden not in roles or role in roles[forbidden]:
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


def _average(rows) -> dict:
    return {
        "n": len(rows),
        "recall@5": sum(r["recall@5"] for r in rows) / len(rows),
        "mrr@10": sum(r["rr"] for r in rows) / len(rows),
    }


def _summarize(rows) -> dict:
    """Group -> split -> averages, over answerable questions only."""
    answerable = [r for r in rows if r["kind"] == "answerable"]
    groups = {}
    for group in [*GROUPS, "all"]:
        for split in [*SPLITS, "all"]:
            chosen = [
                r
                for r in answerable
                if group in (r["group"], "all") and split in (r["split"], "all")
            ]
            if chosen:
                groups.setdefault(group, {})[split] = _average(chosen)
    return groups


def _not_found(rows) -> dict | None:
    """Choose the cut-off on dev questions only, then report it on the held-out ones."""

    def scores(split, kind):
        return [r["top_score"] for r in rows if r["split"] == split and r["kind"] == kind]

    if not scores("dev", "answerable") or not scores("dev", "unanswerable"):
        return None
    chosen = choose_threshold(scores("dev", "answerable"), scores("dev", "unanswerable"))
    report = {"chosen_on": "dev", "threshold": chosen["threshold"]}
    for name, threshold in [("at_chosen", chosen["threshold"]), ("at_app_setting", NOT_FOUND_BELOW)]:
        report[name] = {"threshold": threshold}
        for split in SPLITS:
            answerable, unanswerable = scores(split, "answerable"), scores(split, "unanswerable")
            if answerable and unanswerable:
                report[name][split] = threshold_rates(answerable, unanswerable, threshold)
    return report


def evaluate(conn, questions, methods, embedder, reranker=None) -> dict:
    hidden = {
        (role, doc_key(path))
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
            ranked = [(doc_key(hit.source_path), hit.section, hit.content) for hit in hits]
            leaks += sum((question["role"], doc) in hidden for doc, _, _ in ranked)
            row = {
                "id": question["id"],
                "group": question["group"],
                "split": question["split"],
                "kind": question["kind"],
                "top_score": float(hits[0].score) if hits else 0.0,
                "top": [(doc, section) for doc, section, _ in ranked[:5]],
            }
            if question["kind"] == "answerable":
                row["recall@5"] = recall_at(ranked, question["relevant"])
                row["rr"] = reciprocal_rank(ranked, question["relevant"])
            rows.append(row)

        report[method] = {"leaks": leaks, "groups": _summarize(rows), "questions": rows}
        if method in SCORED and (found := _not_found(rows)):
            report[method]["not_found"] = found
    return report


def _git(*args) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()


def _print(report, questions) -> None:
    text = {q["id"]: q["question"] for q in questions}
    first = next(iter(report.values()))
    for group, splits in first["groups"].items():
        for split in splits:
            print(f"\n{group} / {split}  ({splits[split]['n']} answerable)")
            print(f"  {'method':<10}{'recall@5':>10}{'MRR@10':>9}")
            for method, result in report.items():
                scores = result["groups"][group][split]
                print(f"  {method:<10}{scores['recall@5']:>10.3f}{scores['mrr@10']:>9.3f}")
    print("\nrole leaks: " + ", ".join(f"{m} {r['leaks']}" for m, r in report.items()))
    for method, result in report.items():
        # Held-out misses are listed by id only, so they are not read while tuning.
        misses = [r for r in result["questions"] if r.get("recall@5", 1) < 1]
        dev = [r for r in misses if r["split"] == "dev"]
        print(f"\n{method}: {len(misses)} missing something from the top 5, {len(dev)} of them dev")
        for row in dev:
            top = " › ".join(str(part) for part in row["top"][0]) if row["top"] else "nothing"
            print(f"  {row['id']} {text[row['id']][:60]:<60} first: {top[:70]}")
    for method, result in report.items():
        if found := result.get("not_found"):
            print(f"\n{method}: best 'not found' cut-off on dev is {found['threshold']:.3f}")
            for name in ("at_chosen", "at_app_setting"):
                at = found[name]
                for split in SPLITS:
                    if rates := at.get(split):
                        print(
                            f"  below {at['threshold']:.3f}, {split}: answers"
                            f" {rates['answerable_kept']:.0%} of answerable, refuses"
                            f" {rates['unanswerable_caught']:.0%} of unanswerable"
                        )


def build_corpus(conn, embedder, contracts) -> Summary:
    """Load the eval documents from scratch."""
    # A fresh vector index and the same chunk ids every run; embedding_cache is kept.
    conn.execute("TRUNCATE documents, chunks RESTART IDENTITY CASCADE")
    summary = ingest_path(conn, ROOT / "data" / "policies", embedder, Summary())
    if summary.failed:
        raise SystemExit("\n".join(summary.failed))
    for contract in contracts:
        ingest_document(conn, contract.document, embedder, summary)
    conn.execute("ANALYZE documents, chunks")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evals/run.py")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--split", choices=[*SPLITS, "all"], default="all")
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
    questions = load_questions()
    if args.split != "all":
        questions = [q for q in questions if q["split"] == args.split]
    contracts = [] if args.no_contracts else load_contracts(CUAD, CONTRACTS)
    if args.no_contracts:
        questions = policy_only(questions)
    questions = resolve(questions, contracts)

    settings.database_url = ensure_database(EVAL_DB)
    apply_schema()
    try:
        with connect() as conn:
            conn.autocommit = True
            cached = CachedEmbedder(conn, embedder)
            summary = build_corpus(conn, cached, contracts)
            check_gold(conn, questions)
            reranker = None
            if "rerank" in args.methods:
                reranker = CachedReranker(conn, OpenRouterReranker(key))
            report = evaluate(conn, questions, args.methods, cached, reranker)
    except OpenRouterError as error:
        print(f"stopped: {error}", file=sys.stderr)
        return 1

    _print(report, questions)

    now = datetime.now().astimezone()
    RESULTS.mkdir(exist_ok=True)
    suffix = "" if args.split == "all" else f"-{args.split}"
    path = RESULTS / f"{now:%Y-%m-%d-%H%M%S}{suffix}.json"
    path.write_text(
        json.dumps(
            {
                "run_at": now.isoformat(timespec="seconds"),
                "commit": _git("rev-parse", "--short", "HEAD"),
                "uncommitted_changes": bool(
                    _git("status", "--porcelain", "api", "data", "evals/*.py", "evals/gold")
                ),
                "embedding_model": EMBEDDING_MODEL if needs_key else None,
                "rerank_model": RERANK_MODEL if "rerank" in args.methods else None,
                "chunker_version": chunker.VERSION,
                "split": args.split,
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
