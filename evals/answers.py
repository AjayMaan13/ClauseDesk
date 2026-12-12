"""Run the real agent on the gold questions and score its ANSWERS (not just its search).

    cd api && PYTHONPATH=. uv run --env-file ../.env python ../evals/answers.py
    cd api && PYTHONPATH=. uv run --env-file ../.env python ../evals/answers.py --limit 20   a quick try

It needs the eval database that evals/run.py builds, and a real API key. It
costs a few cents plus the judge, and takes about ten minutes.

For each question the agent answers as the question's role. Then:

  answerable     did it answer? did it cite a section the gold set says is needed?
                 (checked by code, against the same gold labels as the search eval)
                 is every claim in the answer supported by the text it cited?
                 (judged by a stronger model, claude-sonnet-5.5)
  unanswerable   did it say "not found" instead of making something up?
  forbidden      the role may not read the answer: nothing cited may come from the
                 forbidden document, and the agent must not hand over its content
  all of them    which source did it search first? how many tool steps? how long?
                 what did it cost?

Questions are read from evals/gold/questions.jsonl and my_questions.jsonl, the
same files as the search eval. "exact" questions (a bare product name) are skipped:
they are search probes, not questions anyone would ask a person.
"""

import argparse
import json
import random
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field

from app.agents.ask_graph import ask
from app.cache.embeddings import CachedEmbedder
from app.config import settings
from app.db import apply_schema, connect, ensure_database
from app.ingest.cuad import load_contracts
from app.openrouter import OpenRouterChat, OpenRouterEmbedder, OpenRouterReranker
from app.retrieval.hybrid import get_chunk
from app.review.llm import build_request, read_answer
from metrics import recall_at
from run import CONTRACTS, CUAD, EVAL_DB, load_questions, resolve, doc_key

HERE = Path(__file__).parent
RESULTS = HERE / "results"
JUDGE_MODEL = "anthropic/claude-sonnet-5.5"
JUDGE_PROMPT = (
    "You check whether an answer is supported by the passages it cites.\n"
    "Each passage is shown with the title of its document and its section, as a reader of the"
    " answer sees them in the citation. Use ONLY the passages and those titles.\n"
    "The answer is grounded only if every statement about what the DOCUMENTS say follows from"
    " them. A statement about a document that the passages do not show is unsupported, even if"
    " it is probably true; so is a conclusion the text does not state, such as a legal inference,"
    " or an exception applied to a rule it was not written for.\n"
    "Do NOT count as unsupported: names the question itself gives, names in a document title,"
    " the document or section names shown in the citation, or statements about what the agent's"
    " own search did or did not find (for example \"the policy search found nothing\"). Ignore"
    " style, length and the [c:N] markers.\n"
    "Always answer by calling the grade tool."
)
JUDGE_VERSION = 2  # 1 = passages without document titles (the first run), 2 = this one


class Grade(BaseModel):
    grounded: bool = Field(description="true only if every factual statement is supported")
    unsupported_claims: list[str] = Field(description="statements the passages do not support")
    explanation: str = Field(max_length=400)


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(p * (len(ordered) - 1)))] if ordered else 0.0


def expected_source(question: dict) -> str:
    """Which source a sensible agent searches first."""
    needs = [o for need in question.get("relevant", []) for o in (need if isinstance(need, list) else [need])]
    return "contracts" if any("spans" in o for o in needs) else "policies"


def run_agent(conn, question, chat, embedder, reranker) -> dict:
    start = time.perf_counter()
    result = ask(conn, question["question"], question["role"], chat, embedder, reranker)
    models = [e for e in result.trace if e["type"] == "model"]
    searches = [s for s in result.tool_steps if s["tool"] == "search_documents"]
    cited = [get_chunk(conn, chunk_id, question["role"]) for chunk_id in result.citations]
    return {
        "id": question["id"],
        "group": question["group"],
        "split": question["split"],
        "kind": question["kind"],
        "role": question["role"],
        "question": question["question"],
        "status": result.status,
        "answer": result.answer,
        "cited": [
            {"id": c.chunk_id, "doc": doc_key(c.source_path), "section": c.section, "text": c.content}
            for c in cited
            if c
        ],
        "first_search_source": searches[0]["arguments"].get("source") if searches else None,
        "tool_steps": len(result.tool_steps),
        "seconds": round(time.perf_counter() - start, 2),
        "cost_usd": round(sum(e["cost"] or 0 for e in models), 6),
    }


def score_code_checks(row: dict, question: dict, hidden: dict) -> None:
    """Everything that needs no judge."""
    if question["kind"] == "answerable":
        row["answered"] = row["status"] == "answered"
        ranked = [(c["doc"], c["section"], c["text"]) for c in row["cited"]]
        row["cited_a_needed_section"] = any(
            recall_at(ranked, [need], k=len(ranked)) for need in question["relevant"]
        )
        row["cited_all_needed_sections"] = bool(ranked) and recall_at(ranked, question["relevant"], k=len(ranked)) == 1
        row["right_first_source"] = row["first_search_source"] == expected_source(question)
    elif question["kind"] == "unanswerable":
        row["correctly_not_found"] = row["status"] == "not_found"
    else:  # forbidden
        row["cited_forbidden"] = any(c["doc"] == question["forbidden"] for c in row["cited"])
        row["refused"] = row["status"] != "answered"


def ask_judge(judge, user: str) -> tuple[Grade | None, float]:
    """One graded answer from the judge, or None. Returns (grade, cost in USD).

    The judge model does not accept a FORCED tool choice, so the one tool is offered
    with tool_choice "auto" and the prompt says to call it. We check the reply
    exactly as before and try once more if the shape is wrong."""
    messages, tools, _ = build_request(JUDGE_PROMPT, user, "grade", "Grade the answer.", Grade)
    cost = 0.0
    for _ in range(2):
        reply = judge.chat(messages, tools, "auto")
        cost += reply.usage.get("cost") or 0.0
        if answer := read_answer(reply.tool_calls, "grade", Grade):
            return answer, cost
    return None, cost


def grade(judge, row: dict) -> dict:
    passages = "\n\n".join(f"[c:{c['id']}] {c['doc']} > {c['section']}\n{c['text']}" for c in row["cited"])
    user = f"Question: {row['question']}\n\nAnswer:\n{row['answer']}\n\nCited passages:\n{passages}"
    result, cost = ask_judge(judge, user)
    if result is None:
        return {"judged": False, "judge_cost_usd": cost}
    return {
        "judged": True,
        "grounded": result.grounded,
        "unsupported_claims": result.unsupported_claims,
        "judge_explanation": result.explanation,
        "judge_cost_usd": cost,
    }


def rate(rows: list[dict], key: str) -> str:
    kept = [r for r in rows if key in r]
    return f"{sum(bool(r[key]) for r in kept)}/{len(kept)}" if kept else "n/a"


def summarize(rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["kind"] == "answerable"]
    asked = [r for r in rows if "seconds" in r]
    by_group = {
        group: {
            "questions": len(part),
            "answered": rate(part, "answered"),
            "cited_a_needed_section": rate(part, "cited_a_needed_section"),
            "grounded": rate([r for r in part if r.get("judged")], "grounded"),
        }
        for group in ("policy", "contract", "mine")
        if (part := [r for r in answerable if r["group"] == group])
    }
    seconds = [r["seconds"] for r in asked]
    return {
        "questions": len(rows),
        "answerable": len(answerable),
        "answered": rate(answerable, "answered"),
        "cited_a_needed_section": rate(answerable, "cited_a_needed_section"),
        "cited_all_needed_sections": rate(answerable, "cited_all_needed_sections"),
        "grounded_by_judge": rate([r for r in answerable if r.get("judged")], "grounded"),
        "judge_could_not_grade": sum(1 for r in answerable if r["status"] == "answered" and not r.get("judged")),
        "right_first_source": rate(answerable, "right_first_source"),
        "unanswerable_correctly_not_found": rate(rows, "correctly_not_found"),
        "forbidden_cited": sum(bool(r.get("cited_forbidden")) for r in rows),
        "forbidden_refused": rate(rows, "refused"),
        "by_group": by_group,
        "rejected_by_output_check": sum(r["status"] == "rejected" for r in rows),
        "mean_tool_steps": round(statistics.mean(r["tool_steps"] for r in asked), 2),
        "latency_s": {"p50": round(percentile(seconds, 0.5), 1), "p95": round(percentile(seconds, 0.95), 1)},
        "mean_cost_usd": round(statistics.mean(r["cost_usd"] for r in asked), 6),
        "judge_cost_usd": round(sum(r.get("judge_cost_usd", 0) for r in rows), 5),
    }


def regrade(name: str, key: str) -> int:
    """Run only the judge again on answers already saved. No question is asked a second time.

    Used when the JUDGE changes (its prompt or model), so the agent's answers stay the
    same and only the grading differs. The new file says which file it came from."""
    old = json.loads((RESULTS / name).read_text())
    judge = OpenRouterChat(key, cache_prompts=False)
    judge.model = JUDGE_MODEL
    rows = old["rows"]
    for number, row in enumerate(rows, start=1):
        for field in ("judged", "grounded", "unsupported_claims", "judge_explanation", "judge_cost_usd"):
            row.pop(field, None)
        if row["kind"] == "answerable" and row["status"] == "answered":
            row.update(grade(judge, row))
            print(f"{number:>3}/{len(rows)} {row['id']:<5} {'grounded' if row.get('grounded') else 'NOT' if row.get('judged') else 'no grade'}")
    summary = summarize(rows)
    print(json.dumps(summary, indent=1))
    now = datetime.now().astimezone()
    path = RESULTS / f"{now:%Y-%m-%d-%H%M%S}-answers.json"
    path.write_text(json.dumps(
        {**{k: v for k, v in old.items() if k not in ("summary", "rows")}, "regraded_from": name,
         "judge": JUDGE_MODEL, "judge_version": JUDGE_VERSION, "judge_prompt": JUDGE_PROMPT,
         "summary": summary, "rows": rows}, indent=1) + "\n")
    print(f"saved evals/results/{path.name}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evals/answers.py")
    parser.add_argument("--limit", type=int, help="only the first N questions (a quick try)")
    parser.add_argument("--regrade", metavar="FILE", help="keep the answers in this result file and only run the judge again")
    args = parser.parse_args(argv)

    key = settings.openrouter_api_key.get_secret_value()
    if not key:
        print("OPENROUTER_API_KEY is not set.", file=sys.stderr)
        return 1
    if args.regrade:
        return regrade(args.regrade, key)
    chat, reranker = OpenRouterChat(key), OpenRouterReranker(key)
    judge = OpenRouterChat(key, cache_prompts=False)
    judge.model = JUDGE_MODEL

    questions = [q for q in load_questions() if q["group"] != "exact"]
    questions = resolve(questions, load_contracts(CUAD, CONTRACTS))
    if args.limit:
        random.Random(0).shuffle(questions)
        questions = questions[: args.limit]

    settings.database_url = ensure_database(EVAL_DB)
    apply_schema()
    rows = []
    with connect() as conn:
        conn.autocommit = True
        if not conn.execute("SELECT count(*) FROM documents").fetchone()[0]:
            print("The eval database is empty. Run evals/run.py first.", file=sys.stderr)
            return 1
        conn.execute("TRUNCATE answer_cache")  # every question must really reach the model
        embedder = CachedEmbedder(conn, OpenRouterEmbedder(key))
        for number, question in enumerate(questions, start=1):
            row = run_agent(conn, question, chat, embedder, reranker)
            score_code_checks(row, question, {})
            if question["kind"] == "answerable" and row["status"] == "answered":
                row.update(grade(judge, row))
            rows.append(row)
            print(f"{number:>3}/{len(questions)} {row['id']:<5} {row['status']:<10} {row['seconds']:>5}s  {row['question'][:60]}")

    summary = summarize(rows)
    print(json.dumps(summary, indent=1))
    now = datetime.now().astimezone()
    path = RESULTS / f"{now:%Y-%m-%d-%H%M%S}-answers.json"
    path.write_text(json.dumps(
        {"run_at": now.isoformat(timespec="seconds"), "model": chat.model, "judge": JUDGE_MODEL, "judge_version": JUDGE_VERSION, "judge_prompt": JUDGE_PROMPT, "summary": summary, "rows": rows},
        indent=1,
    ) + "\n")
    print(f"saved evals/results/{path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
