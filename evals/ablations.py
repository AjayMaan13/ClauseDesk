"""Side comparisons quoted in README §9. Report only: nothing here changes the app.

    cd api && PYTHONPATH=. uv run --env-file ../.env python ../evals/ablations.py

1. The keyword ranking's length normalization, on dev questions only.
2. What the reranker is given: hybrid candidates, vector-only candidates, or
   hybrid candidates searched within the right source, as the agent can do.
"""

import json
import sys
from datetime import datetime

from app.cache.embeddings import CachedEmbedder
from app.config import settings
from app.db import apply_schema, connect, ensure_database
from app.ingest.cuad import load_contracts
from app.openrouter import (
    RERANK_MODEL,
    OpenRouterEmbedder,
    OpenRouterError,
    OpenRouterReranker,
)
from app.retrieval.hybrid import hybrid, keyword, vector
from app.retrieval.rerank import rerank
from metrics import recall_at, reciprocal_rank
from run import (
    CONTRACTS,
    CUAD,
    DEPTH,
    EVAL_DB,
    GROUPS,
    RESULTS,
    SPLITS,
    CachedReranker,
    build_corpus,
    check_gold,
    doc_key,
    load_questions,
    resolve,
)

NORMALIZATIONS = [0, 1, 2]
VARIANTS = ["hybrid", "vector", "hybrid_right_source"]


def _ranked(hits):
    return [(doc_key(hit.source_path), hit.section, hit.content) for hit in hits]


def _mean(rows, name):
    return {key: round(sum(r[name][key] for r in rows) / len(rows), 3) for key in rows[0][name]}


def _by_group(rows, names, splits):
    table = {}
    for group in [*GROUPS, "all"]:
        for split in splits:
            chosen = [
                r for r in rows if group in (r["group"], "all") and split in (r["split"], "all")
            ]
            if chosen:
                table.setdefault(group, {})[split] = {
                    "n": len(chosen),
                    **{name: _mean(chosen, name) for name in names},
                }
    return table


def keyword_normalization(conn, questions):
    rows = []
    for question in (q for q in questions if q["split"] == "dev"):
        row = {"id": question["id"], "group": question["group"], "split": "dev"}
        for value in NORMALIZATIONS:
            ranked = _ranked(
                keyword(conn, question["question"], question["role"], DEPTH, normalization=value)
            )
            row[str(value)] = {
                "recall@5": recall_at(ranked, question["relevant"]),
                "mrr@10": reciprocal_rank(ranked, question["relevant"]),
            }
        rows.append(row)
    return _by_group(rows, [str(value) for value in NORMALIZATIONS], ["dev"])


def reranker_candidates(conn, questions, embedder, reranker):
    rows = []
    vectors = embedder.embed([q["question"] for q in questions])
    for question, query_vector in zip(questions, vectors):
        text, role, relevant = question["question"], question["role"], question["relevant"]
        first = relevant[0][0] if isinstance(relevant[0], list) else relevant[0]
        source = "contracts" if "spans" in first else "policies"
        candidates = {
            "hybrid": hybrid(conn, text, query_vector, role),
            "vector": vector(conn, query_vector, role),
            "hybrid_right_source": hybrid(conn, text, query_vector, role, source=source),
        }
        row = {"id": question["id"], "group": question["group"], "split": question["split"]}
        for name, found in candidates.items():
            hits, reranked = rerank(reranker, text, found, DEPTH)
            if found and not reranked:
                raise OpenRouterError("reranking failed (see the warning above)")
            ranked = _ranked(hits)
            row[name] = {
                "candidate_recall@20": recall_at(_ranked(found), relevant, len(found)),
                "recall@5": recall_at(ranked, relevant),
                "mrr@10": reciprocal_rank(ranked, relevant),
            }
            if name == "hybrid" and question["group"] == "contract":
                row["right_contract_in_top5"] = any(d == first["doc"] for d, _, _ in ranked[:5])
        rows.append(row)

    missed = [r for r in rows if r["group"] == "contract" and r["hybrid"]["recall@5"] < 1]
    return {
        "summary": _by_group(rows, VARIANTS, [*SPLITS, "all"]),
        "contract_misses": {
            "reranked_hybrid": len(missed),
            "with_the_right_contract_in_top5": sum(r["right_contract_in_top5"] for r in missed),
        },
        "questions": rows,
    }


def main() -> int:
    key = settings.openrouter_api_key.get_secret_value()
    if not key or not CUAD.is_file():
        print("needs OPENROUTER_API_KEY and data/cuad/CUAD_v1.json", file=sys.stderr)
        return 1
    contracts = load_contracts(CUAD, CONTRACTS)
    questions = resolve([q for q in load_questions() if q["kind"] == "answerable"], contracts)

    settings.database_url = ensure_database(EVAL_DB)
    apply_schema()
    try:
        with connect() as conn:
            conn.autocommit = True
            embedder = CachedEmbedder(conn, OpenRouterEmbedder(key))
            build_corpus(conn, embedder, contracts)
            check_gold(conn, questions)
            reranker = CachedReranker(conn, OpenRouterReranker(key))
            result = {
                "rerank_model": RERANK_MODEL,
                "keyword_normalization": keyword_normalization(conn, questions),
                "reranker_candidates": reranker_candidates(conn, questions, embedder, reranker),
            }
    except OpenRouterError as error:
        print(f"stopped: {error}", file=sys.stderr)
        return 1

    for name, table in (
        ("keyword normalization", result["keyword_normalization"]),
        ("reranker candidates", result["reranker_candidates"]["summary"]),
    ):
        print(f"\n{name}")
        for group, splits in table.items():
            for split, values in splits.items():
                print(f"  {group} / {split}: {values}")
    print(result["reranker_candidates"]["contract_misses"])

    now = datetime.now().astimezone()
    path = RESULTS / f"{now:%Y-%m-%d-%H%M%S}-ablations.json"
    path.write_text(json.dumps({"run_at": now.isoformat(timespec="seconds"), **result}, indent=1) + "\n")
    print(f"\nsaved {path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
