from pathlib import Path

import pytest

from app.ingest.pipeline import ingest_path
from app.openrouter import OpenRouterError
from metrics import choose_threshold, recall_at, reciprocal_rank
from run import check_gold, evaluate, load_questions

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


def test_gold_set_shape():
    questions = load_questions()
    kinds = [q["kind"] for q in questions]
    assert [kinds.count(k) for k in ("answerable", "unanswerable", "forbidden")] == [35, 10, 5]
    assert len({q["id"] for q in questions}) == len(questions)
    assert len({q["question"] for q in questions}) == len(questions)


@pytest.fixture
def corpus(conn, embedder):
    ingest_path(conn, POLICIES, embedder)
    return conn


def test_gold_set_matches_the_policies(corpus):
    check_gold(corpus, load_questions())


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
        corpus, load_questions(), ["keyword", "vector", "hybrid", "rerank"], embedder, Reranker()
    )
    for result in report.values():
        assert result["leaks"] == 0
        assert 0 <= result["mrr@10"] <= 1 and 0 <= result["recall@5"] <= 1
    assert "not_found" in report["rerank"] and "not_found" not in report["hybrid"]


def test_a_failed_reranker_is_not_reported_as_reranked(corpus, embedder):
    with pytest.raises(OpenRouterError):
        evaluate(corpus, load_questions(), ["rerank"], embedder, Reranker(broken=True))
