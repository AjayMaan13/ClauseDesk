from collections import Counter
from pathlib import Path

import pytest

from app.ingest.cuad import Contract, Span
from app.ingest.parse import Metadata, Page, ParsedDocument
from app.ingest.pipeline import ingest_path
from app.openrouter import OpenRouterError
from metrics import choose_threshold, matches, recall_at, reciprocal_rank
from run import (
    GOLD,
    MINE,
    CachedReranker,
    check_gold,
    doc_key,
    evaluate,
    load_questions,
    not_found_report,
    policy_only,
    resolve,
)

POLICIES = Path(__file__).parents[2] / "data" / "policies"

A, B, C = ("d", "a"), ("d", "b"), ("d", "c")
NEED_A = {"doc": "d", "section": "a"}
NEED_B = {"doc": "d", "section": "b"}
NEED_C = {"doc": "d", "section": "c"}


def test_recall_counts_each_needed_section():
    assert recall_at([A, C], [NEED_A, NEED_B]) == 0.5
    assert recall_at([C, C, C, C, C, A], [NEED_A]) == 0.0  # sixth place
    assert recall_at([C, A], [[NEED_A, NEED_B]]) == 1.0  # either will do


def test_reciprocal_rank():
    assert reciprocal_rank([C, B, A], [NEED_A, NEED_B]) == 0.5
    assert reciprocal_rank([C], [NEED_A]) == 0.0


def test_threshold_separates_the_groups():
    found = choose_threshold([0.9, 0.8, 0.7], [0.2, 0.1])
    assert 0.2 < found["threshold"] < 0.7
    assert (found["answerable_kept"], found["unanswerable_caught"]) == (1.0, 1.0)


def test_threshold_with_overlap_refuses_as_little_as_it_can():
    found = choose_threshold([0.5, 0.6], [0.5, 0.6])
    assert found["answerable_kept"] == 1.0


def test_a_span_must_be_inside_the_chunk_of_the_right_contract():
    need = {"doc": "x", "spans": ["Governed by the laws of Ontario"]}
    assert matches(("x", None, "It is governed by\n   the LAWS of Ontario."), need)
    assert not matches(("y", None, "Governed by the laws of Ontario"), need)
    assert not matches(("x", "Governed by the laws of Ontario", "Net 45."), need)  # heading only


def test_dots_in_a_contract_title_are_not_a_file_suffix():
    assert doc_key("cuad/ACME_EX-99.(H)(2)-SPONSORSHIP") == "ACME_EX-99.(H)(2)-SPONSORSHIP"
    assert doc_key("policies/leave-policy.md") == "leave-policy"


def contract(title, clauses):
    metadata = Metadata(title=title, doc_type="contract", department="legal", allowed_roles=["legal"])
    return Contract(ParsedDocument(f"cuad/{title}", metadata, [Page(None, "text")]), clauses)


def test_contract_needs_become_the_labelled_text():
    acme = contract("ACME", {"Insurance": [Span(0, "must be insured")], "Audit Rights": []})
    need = {"contract": "ACME", "category": "Insurance"}
    (question,) = resolve([{"id": "x", "relevant": [need]}], [acme])
    assert question["relevant"] == [{"doc": "ACME", "spans": ["must be insured"]}]
    for bad in ({"contract": "ACME", "category": "Audit Rights"}, {"contract": "?", "term": "t"}):
        with pytest.raises(SystemExit):
            resolve([{"id": "x", "relevant": [bad]}], [acme])


def test_gold_set_shape():
    questions = load_questions(GOLD)
    counts = Counter((q["group"], q["kind"], q["split"]) for q in questions)
    assert counts == {
        ("policy", "answerable", "dev"): 19,
        ("policy", "answerable", "test"): 18,
        ("policy", "unanswerable", "dev"): 10,
        ("policy", "unanswerable", "test"): 10,
        ("policy", "forbidden", "dev"): 3,
        ("policy", "forbidden", "test"): 2,
        ("contract", "answerable", "dev"): 28,
        ("contract", "answerable", "test"): 28,
        ("contract", "forbidden", "dev"): 2,
        ("contract", "forbidden", "test"): 2,
        ("exact", "answerable", "dev"): 16,
        ("exact", "answerable", "test"): 16,
    }
    assert len({q["question"] for q in questions}) == len(questions)


def test_dev_and_held_out_never_share_a_contract():
    seen = {"dev": set(), "test": set()}
    for question in load_questions(GOLD):
        if question["group"] == "contract" and question["kind"] == "answerable":
            seen[question["split"]].add(question["relevant"][0]["contract"])
    assert not seen["dev"] & seen["test"]


def test_own_questions_may_leave_out_the_defaults(tmp_path):
    path = tmp_path / "mine.jsonl"
    path.write_text('# a comment\n\n{"id": "m1", "role": "hr", "question": "q", "kind": "unanswerable"}\n')
    (question,) = load_questions(path)
    assert (question["group"], question["split"]) == ("mine", "test")
    load_questions(MINE)  # the shipped file parses, filled in or not
    path.write_text('{"id": "m1", "role": "hr", "question": "q"}\n')
    with pytest.raises(SystemExit, match="relevant"):
        load_questions(path)


def test_the_cut_off_is_chosen_on_dev_only():
    rows = [
        {"split": split, "kind": kind, "top_score": score}
        for split, kind, score in [
            ("dev", "answerable", 0.8),
            ("dev", "unanswerable", 0.2),
            ("test", "answerable", 0.4),
            ("test", "unanswerable", 0.9),
        ]
    ]
    found = not_found_report(rows)
    assert found["threshold"] == pytest.approx(0.5)
    assert found["at_chosen"]["test"] == {"answerable_kept": 0.0, "unanswerable_caught": 0.0}


def test_rerank_scores_are_paid_for_once(conn):
    class Counting:
        model = "m"
        calls = 0

        def rerank(self, query, documents, top_n):
            self.calls += 1
            return [(0, 0.5)]

    conn.execute("DROP TABLE IF EXISTS rerank_cache")
    inner = Counting()
    cached = CachedReranker(conn, inner)
    assert cached.rerank("q", ["a"], 1) == cached.rerank("q", ["a"], 1) == [(0, 0.5)]
    assert inner.calls == 1


@pytest.fixture
def corpus(conn, embedder):
    ingest_path(conn, POLICIES, embedder)
    return conn


def policy_questions():
    return policy_only(load_questions(GOLD))


def test_gold_set_matches_the_policies(corpus):
    check_gold(corpus, policy_questions())


def test_a_term_found_in_two_documents_stops_the_run(corpus):
    need = {"doc": "leave-policy", "spans": ["Larkfield"], "unique": True}
    with pytest.raises(SystemExit, match="also in"):
        check_gold(corpus, [{"id": "x", "role": "hr", "relevant": [need]}])


def test_gold_typo_stops_the_run(corpus):
    bad = {"id": "x", "role": "hr", "relevant": [{"doc": "leave-policy", "section": "Vacaton"}]}
    with pytest.raises(SystemExit, match="Vacaton"):
        check_gold(corpus, [bad])


class Reranker:
    def __init__(self, broken=False):
        self.broken = broken

    def rerank(self, query, documents, top_n):
        if self.broken:
            raise OpenRouterError("down")
        return [(index, 0.5) for index in range(top_n)]


def test_every_method_runs_without_leaks(corpus, embedder):
    report = evaluate(
        corpus, policy_questions(), ["keyword", "vector", "hybrid", "rerank"], embedder, Reranker()
    )
    for result in report.values():
        assert result["leaks"] == 0
        assert set(result["groups"]) == {"policy", "exact", "all"}
        for splits in result["groups"].values():
            for scores in splits.values():
                assert 0 <= scores["mrr@10"] <= 1 and 0 <= scores["recall@5"] <= 1
    assert "not_found" in report["rerank"] and "not_found" not in report["hybrid"]


def test_a_failed_reranker_is_not_reported_as_reranked(corpus, embedder):
    with pytest.raises(OpenRouterError):
        evaluate(corpus, policy_questions(), ["rerank"], embedder, Reranker(broken=True))
