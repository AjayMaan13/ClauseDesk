from pathlib import Path

import pytest

from app.cache.embeddings import CachedEmbedder
from app.ingest.pipeline import ingest_path
from app.openrouter import OpenRouterError
from app.retrieval.hybrid import Hit, fuse, get_chunk, hybrid, keyword, vector
from app.retrieval.rerank import rerank
from app.retrieval.search import search

POLICIES = Path(__file__).parents[2] / "data" / "policies"
RESTRICTED = {
    "policies/compensation-guidelines.md": {"hr"},
    "policies/negotiation-playbook.md": {"legal"},
}


def hit(chunk_id, score=0.0):
    return Hit(chunk_id, "p", "t", None, None, "c", score)


@pytest.fixture
def corpus(conn, embedder):
    ingest_path(conn, POLICIES, embedder)
    return conn


def test_fusion_rewards_agreement():
    fused = fuse([hit(1), hit(2), hit(3)], [hit(3), hit(4)])
    assert [h.chunk_id for h in fused] == [3, 1, 2, 4]
    assert fused[0].score == pytest.approx(1 / 63 + 1 / 61)


def test_keyword_search_needs_only_some_words(corpus):
    top = keyword(corpus, "Who approves a $40,000 purchase?", "procurement")
    assert "policies/purchasing-approval-policy.md" in {h.source_path for h in top}


@pytest.mark.parametrize(
    "question", ["", "the of and", "a & b | !c", "'quoted' (x) <-> y:*", "50% \\ back"]
)
def test_keyword_search_survives_odd_input(corpus, question):
    keyword(corpus, question, "legal")


def everything(conn, embedder, question, role):
    """Results of all three searches, asking for more rows than exist."""
    (query_vector,) = embedder.embed([question])
    return [
        keyword(conn, question, role, 500),
        vector(conn, query_vector, role, 500),
        hybrid(conn, question, query_vector, role, 500),
    ]


@pytest.mark.parametrize("role", ["procurement", "hr", "legal"])
@pytest.mark.parametrize(
    "question", ["salary bands annual base level", "privileged fallback positions vendor"]
)
def test_no_search_returns_another_roles_documents(corpus, embedder, role, question):
    for results in everything(corpus, embedder, question, role):
        assert results  # not passing just because nothing came back
        for result in results:
            assert role in RESTRICTED.get(result.source_path, {role})


def test_the_owning_role_does_find_them(corpus, embedder):
    for results in everything(corpus, embedder, "salary bands", "hr"):
        assert "policies/compensation-guidelines.md" in {h.source_path for h in results}


def test_unknown_role_sees_nothing(corpus, embedder):
    assert everything(corpus, embedder, "salary", "admin") == [[], [], []]


def test_chunk_by_id_is_role_checked(corpus):
    rows = corpus.execute(
        "SELECT c.id FROM chunks c JOIN documents d ON d.id = c.document_id"
        " WHERE d.source_path = 'policies/compensation-guidelines.md'"
    ).fetchall()
    assert rows
    for (chunk_id,) in rows:
        assert get_chunk(corpus, chunk_id, "hr") is not None
        assert get_chunk(corpus, chunk_id, "procurement") is None
        assert get_chunk(corpus, chunk_id, "legal") is None


class Reranker:
    def __init__(self, order=None):
        self.order = order

    def rerank(self, query, documents, top_n):
        if self.order is None:
            raise OpenRouterError("down")
        return [(index, 1.0 - place / 10) for place, index in enumerate(self.order[:top_n])]


def test_rerank_reorders():
    assert rerank(Reranker([2, 0, 1]), "q", [hit(1), hit(2), hit(3)], 2) == (
        [hit(3, 1.0), hit(1, 0.9)],
        True,
    )


def test_rerank_failure_keeps_fused_order():
    assert rerank(Reranker(), "q", [hit(1), hit(2), hit(3)], 2) == ([hit(1), hit(2)], False)


def test_search_still_works_when_the_reranker_is_down(corpus, embedder):
    result = search(corpus, "vacation days", "procurement", embedder, Reranker())
    assert len(result.hits) == 5 and not result.reranked


def test_search_works_through_the_embedding_cache(corpus, embedder):
    """The app embeds questions through the cache, which returns Vector objects."""
    cached = CachedEmbedder(corpus, embedder)
    for _ in ("miss", "hit"):
        assert search(corpus, "vacation days", "hr", cached, Reranker()).hits
