"""Compare keyword, vector, hybrid and reranked search on the gold questions.

    cd api && PYTHONPATH=. uv run --env-file ../.env python ../evals/run.py

What it does, in order:
  1. Load the gold questions (questions with a known right answer).
  2. Build a fresh eval database from data/, so results are repeatable.
  3. Check the gold set against the documents (a typo must not look like a miss).
  4. Run each search method on every question and score the results.
  5. Print tables and save everything to evals/results/.

Embeddings and rerank scores are cached in the eval database, so a repeat run
costs nothing. Use --split dev while tuning, so the held-out questions stay unseen.

The two scores (see metrics.py):
  recall@5  of the sections the answer needs, how many are in the top 5?
  MRR@10    1 / position of the first useful result (1.0 = first place).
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
CONTRACTS = 200  # the first N contracts in CUAD; most only act as distractors
EVAL_DB = "clausedesk_eval"
METHODS = ["keyword", "vector", "hybrid", "rerank"]
GROUPS = ["policy", "contract", "exact", "mine"]  # kinds of question, reported separately
SPLITS = ["dev", "test"]  # dev: used for tuning. test: held out, never tuned on
DEPTH = 10  # results kept per question (MRR looks at the top 10)
# Only these methods give scores that can serve as a "not found" cut-off.
# Rank-fusion and keyword scores depend on the corpus, so a cut-off on them means nothing.
SCORED = {"vector", "rerank"}


# =============================================================================
# 1. Questions
#
# A gold question looks like this (one JSON object per line):
#   {"id": "q001", "group": "policy", "split": "dev", "role": "procurement",
#    "question": "Who has to sign off on a $40k tool?", "kind": "answerable",
#    "relevant": [{"doc": "purchasing-approval-policy", "section": "Approval thresholds"}]}
# "relevant" lists what a good answer needs. An item can also be a list of
# alternatives, any one of which will do.
# =============================================================================


def load_questions(*paths: Path) -> list[dict]:
    """Read the gold files. Blank lines and lines starting with # are skipped."""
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


def all_options(question):
    """Every {doc, section|spans} item in a question's "relevant", alternatives included."""
    for need in question.get("relevant", []):
        yield from need if isinstance(need, list) else [need]


def policy_only(questions) -> list[dict]:
    """The questions that can still be asked when no contracts are loaded."""
    policies = {path.stem for path in (ROOT / "data" / "policies").glob("*.md")}
    return [
        question
        for question in questions
        if question.get("forbidden", "leave-policy") in policies
        and not any("contract" in option for option in all_options(question))
    ]


def resolve(questions, contracts) -> list[dict]:
    """Turn contract references into text that a result must contain.

    The gold file says {"contract": "X", "category": "Governing Law"}. CUAD's
    expert labels say which text in contract X is the governing-law clause, so
    that text becomes the "spans" a result has to contain. A {"contract", "term"}
    reference works the same way with an exact phrase.
    """
    by_title = {contract.document.metadata.title: contract for contract in contracts}

    def resolve_option(question_id, option):
        if "contract" not in option:
            return option  # a policy section: nothing to look up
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
            relevant = []
            for need in question["relevant"]:
                if isinstance(need, list):
                    relevant.append([resolve_option(question["id"], o) for o in need])
                else:
                    relevant.append(resolve_option(question["id"], need))
            question = {**question, "relevant": relevant}
        resolved.append(question)
    return resolved


# =============================================================================
# 2. Check the gold set against the documents
# =============================================================================


def doc_key(source_path: str) -> str:
    """How the gold set names a document: "policies/leave-policy.md" -> "leave-policy".
    CUAD titles contain dots, so those are only stripped of their "cuad/" prefix."""
    if source_path.startswith("cuad/"):
        return source_path.removeprefix("cuad/")
    return Path(source_path).stem


def check_gold(conn, questions) -> None:
    """Stop if the gold set does not match the documents.

    A typo in a section name would look like a search failure, and a question
    whose answer the role may not read could never be answered. Both are
    mistakes in the gold set, so we fail loudly here instead.
    """
    chunks_by_doc: dict[str, list] = {}  # document -> [(document, section, content)]
    roles_by_doc: dict[str, set] = {}  # document -> roles that may read it
    for path, section, content, allowed in conn.execute(
        "SELECT d.source_path, c.section, c.content, d.allowed_roles"
        " FROM chunks c JOIN documents d ON d.id = c.document_id"
    ):
        doc = doc_key(path)
        chunks_by_doc.setdefault(doc, []).append((doc, section, content))
        roles_by_doc[doc] = set(allowed)

    problems = []
    for question in questions:
        role = question["role"]

        for option in all_options(question):
            doc = option["doc"]
            exists = any(matches(chunk, option) for chunk in chunks_by_doc.get(doc, []))
            if not exists or role not in roles_by_doc[doc]:
                what = option.get("section") or option.get("spans", [""])[0][:60]
                problems.append(f"{question['id']}: {doc} / {what!r} missing or hidden from {role}")

            if option.get("unique"):  # a phrase that must appear in only one contract
                elsewhere = [
                    other
                    for other, rows in chunks_by_doc.items()
                    if other != doc and any(matches((doc, s, c), option) for _, s, c in rows)
                ]
                if elsewhere:
                    problems.append(
                        f"{question['id']}: {option['spans'][0]!r} is also in {elsewhere[:3]}"
                    )

        if forbidden := question.get("forbidden"):  # a document this role must not see
            if forbidden not in roles_by_doc or role in roles_by_doc[forbidden]:
                problems.append(f"{question['id']}: {forbidden} is not hidden from {role}")

    if problems:
        raise SystemExit("gold set does not match the documents:\n" + "\n".join(problems))


# =============================================================================
# 3. Run the searches and score them
# =============================================================================


class PlaceholderEmbedder:
    """Stands in for the real embedder in keyword-only runs. Vectors are
    stored (the column requires them) but never searched."""

    model = "placeholder"
    calls = 0

    def embed(self, texts):
        return [[1.0] + [0.0] * 1535 for _ in texts]


class CachedReranker:
    """Never pay twice to rerank the same candidates for the same question.
    Like CachedEmbedder, but the key is (model, question, candidate texts, top_n)."""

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

        row = self._conn.execute("SELECT result FROM rerank_cache WHERE key = %s", (key,)).fetchone()
        if row:
            return [tuple(item) for item in row[0]]

        result = self._reranker.rerank(query, documents, top_n)
        self._conn.execute(
            "INSERT INTO rerank_cache VALUES (%s, %s) ON CONFLICT DO NOTHING",
            (key, Jsonb(result)),
        )
        return result


def search_with(conn, method, question, role, query_vector, reranker):
    """Run one search method and return its top DEPTH hits."""
    if method == "keyword":
        return keyword(conn, question, role, DEPTH)
    if method == "vector":
        return vector(conn, query_vector, role, DEPTH)
    if method == "hybrid":
        return hybrid(conn, question, query_vector, role, DEPTH)

    # method == "rerank": hybrid candidates, re-ordered by the reranker
    candidates = hybrid(conn, question, query_vector, role)
    hits, reranked = rerank(reranker, question, candidates, DEPTH)
    if candidates and not reranked:
        # The app may fall back to fused order when the reranker is down.
        # An eval must not report fused results as if they were reranked.
        raise OpenRouterError("reranking failed (see the warning above)")
    return hits


def hidden_documents(conn) -> set[tuple[str, str]]:
    """(role, document) pairs where the role must NOT be able to read the document."""
    return {
        (role, doc_key(path))
        for path, allowed in conn.execute("SELECT source_path, allowed_roles FROM documents")
        for role in ("procurement", "hr", "legal")
        if role not in allowed
    }


def score_question(question, hits, hidden) -> tuple[dict, int]:
    """Score one question. Returns (result row, number of leaked results).

    A leak is a hit from a document the role may not read. It must always be 0.
    """
    ranked = [(doc_key(hit.source_path), hit.section, hit.content) for hit in hits]
    leaks = sum((question["role"], doc) in hidden for doc, _, _ in ranked)

    row = {
        "id": question["id"],
        "group": question["group"],
        "split": question["split"],
        "kind": question["kind"],
        "top_score": float(hits[0].score) if hits else 0.0,
        "top": [(doc, section) for doc, section, _ in ranked[:5]],
    }
    if question["kind"] == "answerable":  # unanswerable questions have no right answer to score
        row["recall@5"] = recall_at(ranked, question["relevant"])
        row["rr"] = reciprocal_rank(ranked, question["relevant"])
    return row, leaks


def evaluate(conn, questions, methods, embedder, reranker=None) -> dict:
    """Run every method on every question. Returns {method: {leaks, groups, questions, ...}}."""
    hidden = hidden_documents(conn)

    # Embed all questions in one batch (cached). Keyword search needs no vectors.
    vectors = [None] * len(questions)
    if set(methods) - {"keyword"}:
        vectors = embedder.embed([q["question"] for q in questions])

    report = {}
    for method in methods:
        rows, leaks = [], 0
        for question, query_vector in zip(questions, vectors):
            hits = search_with(
                conn, method, question["question"], question["role"], query_vector, reranker
            )
            row, row_leaks = score_question(question, hits, hidden)
            rows.append(row)
            leaks += row_leaks

        report[method] = {"leaks": leaks, "groups": summarize(rows), "questions": rows}
        if method in SCORED and (found := not_found_report(rows)):
            report[method]["not_found"] = found
    return report


# =============================================================================
# 4. Summaries
# =============================================================================


def average(rows) -> dict:
    return {
        "n": len(rows),
        "recall@5": sum(r["recall@5"] for r in rows) / len(rows),
        "mrr@10": sum(r["rr"] for r in rows) / len(rows),
    }


def summarize(rows) -> dict:
    """{group: {split: averages}} over the answerable questions.
    "all" means every group, or every split."""
    answerable = [r for r in rows if r["kind"] == "answerable"]
    summary = {}
    for group in [*GROUPS, "all"]:
        for split in [*SPLITS, "all"]:
            chosen = [
                r
                for r in answerable
                if group in (r["group"], "all") and split in (r["split"], "all")
            ]
            if chosen:
                summary.setdefault(group, {})[split] = average(chosen)
    return summary


def not_found_report(rows) -> dict | None:
    """How well can a score cut-off tell "not covered" questions from answerable ones?

    The cut-off is chosen on dev questions only, then reported on the held-out
    ones too. A cut-off tuned and judged on the same questions would look better
    than it is.
    """

    def top_scores(split, kind):
        return [r["top_score"] for r in rows if r["split"] == split and r["kind"] == kind]

    if not top_scores("dev", "answerable") or not top_scores("dev", "unanswerable"):
        return None

    chosen = choose_threshold(top_scores("dev", "answerable"), top_scores("dev", "unanswerable"))
    report = {"chosen_on": "dev", "threshold": chosen["threshold"]}

    # Report two cut-offs: the best one found here, and the one the app uses.
    for name, threshold in [("at_chosen", chosen["threshold"]), ("at_app_setting", NOT_FOUND_BELOW)]:
        report[name] = {"threshold": threshold}
        for split in SPLITS:
            answerable, unanswerable = top_scores(split, "answerable"), top_scores(split, "unanswerable")
            if answerable and unanswerable:
                report[name][split] = threshold_rates(answerable, unanswerable, threshold)
    return report


# =============================================================================
# 5. Output
# =============================================================================


def print_tables(report) -> None:
    first = next(iter(report.values()))
    for group, splits in first["groups"].items():
        for split in splits:
            print(f"\n{group} / {split}  ({splits[split]['n']} answerable)")
            print(f"  {'method':<10}{'recall@5':>10}{'MRR@10':>9}")
            for method, result in report.items():
                scores = result["groups"][group][split]
                print(f"  {method:<10}{scores['recall@5']:>10.3f}{scores['mrr@10']:>9.3f}")


def print_misses(report, questions) -> None:
    text = {q["id"]: q["question"] for q in questions}
    print("\nrole leaks: " + ", ".join(f"{m} {r['leaks']}" for m, r in report.items()))
    for method, result in report.items():
        misses = [r for r in result["questions"] if r.get("recall@5", 1) < 1]
        dev = [r for r in misses if r["split"] == "dev"]
        print(f"\n{method}: {len(misses)} missing something from the top 5, {len(dev)} of them dev")
        # Only dev misses are shown in detail, so held-out ones are not read while tuning.
        for row in dev:
            top = " › ".join(str(part) for part in row["top"][0]) if row["top"] else "nothing"
            print(f"  {row['id']} {text[row['id']][:60]:<60} first: {top[:70]}")


def print_thresholds(report) -> None:
    for method, result in report.items():
        found = result.get("not_found")
        if not found:
            continue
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


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def save_report(report, args, questions, summary, needs_key) -> Path:
    """Write the full report as JSON, with what is needed to reproduce it."""
    now = datetime.now().astimezone()
    RESULTS.mkdir(exist_ok=True)
    suffix = "" if args.split == "all" else f"-{args.split}"
    path = RESULTS / f"{now:%Y-%m-%d-%H%M%S}{suffix}.json"
    path.write_text(
        json.dumps(
            {
                "run_at": now.isoformat(timespec="seconds"),
                "commit": git("rev-parse", "--short", "HEAD"),
                "uncommitted_changes": bool(
                    git("status", "--porcelain", "api", "data", "evals/*.py", "evals/gold")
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
    return path


# =============================================================================
# 6. The command
# =============================================================================


def build_corpus(conn, embedder, contracts) -> Summary:
    """Load the eval documents from scratch: all policies, then the contracts."""
    # Emptying the tables gives a fresh vector index and the same chunk ids on
    # every run. embedding_cache is kept, so this costs nothing the second time.
    conn.execute("TRUNCATE documents, chunks RESTART IDENTITY CASCADE")
    summary = ingest_path(conn, ROOT / "data" / "policies", embedder, Summary())
    if summary.failed:
        raise SystemExit("\n".join(summary.failed))
    for contract in contracts:
        ingest_document(conn, contract.document, embedder, summary)
    conn.execute("ANALYZE documents, chunks")  # fresh statistics for the query planner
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

    # Load and prepare the questions.
    questions = load_questions()
    if args.split != "all":
        questions = [q for q in questions if q["split"] == args.split]
    if args.no_contracts:
        contracts = []
        questions = policy_only(questions)
    else:
        contracts = load_contracts(CUAD, CONTRACTS)
    questions = resolve(questions, contracts)

    # Build the eval database, check the gold set, run the searches.
    embedder = OpenRouterEmbedder(key) if needs_key else PlaceholderEmbedder()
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

    print_tables(report)
    print_misses(report, questions)
    print_thresholds(report)
    path = save_report(report, args, questions, summary, needs_key)
    print(f"\nsaved {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
