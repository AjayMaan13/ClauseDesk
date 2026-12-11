"""Keyword, vector and hybrid search. The role filter is inside every query."""

from dataclasses import dataclass, replace

from pgvector import Vector

RRF_K = 60
CANDIDATES = 20


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    source_path: str
    title: str
    section: str | None
    page: int | None
    content: str
    score: float


COLUMNS = "c.id, d.source_path, d.title, c.section, c.page, c.content"
ALLOWED = "%(role)s = ANY(d.allowed_roles)"
FROM = "FROM chunks c JOIN documents d ON d.id = c.document_id"
# Optional narrowing, so long contracts cannot crowd out short policies.
# Fixed SQL looked up by name: caller input never reaches the query text.
SOURCES = {
    None: "TRUE",
    "policies": "d.doc_type <> 'contract'",
    "contracts": "d.doc_type = 'contract'",
}


def keyword(
    conn,
    question: str,
    role: str,
    limit: int = CANDIDATES,
    source: str | None = None,
    normalization: int = 2,
) -> list[Hit]:
    """Postgres full-text search matching any word of the question.

    plainto_tsquery alone requires every word, so most questions find nothing.
    The rank is divided by chunk length (normalization 2). Without it, long
    contract chunks bury short policy sections: see evals/results/.
    """
    rows = conn.execute(
        f"""
        WITH q AS (
          SELECT replace(plainto_tsquery('english', %(question)s)::text,
                         '&', '|')::tsquery AS tsq
        )
        SELECT {COLUMNS}, ts_rank_cd(c.tsv, q.tsq, %(normalization)s) AS score
        {FROM} CROSS JOIN q
        WHERE {ALLOWED} AND {SOURCES[source]} AND c.tsv @@ q.tsq
        ORDER BY score DESC, c.id
        LIMIT %(limit)s
        """,
        {"question": question, "role": role, "limit": limit, "normalization": normalization},
    ).fetchall()
    return [Hit(*row) for row in rows]


def vector(
    conn, query_vector, role: str, limit: int = CANDIDATES, source: str | None = None
) -> list[Hit]:
    """Nearest chunks by cosine distance. Score is cosine similarity."""
    if not isinstance(query_vector, Vector):  # the embedding cache returns Vector
        query_vector = Vector(query_vector)
    # With a WHERE filter, a plain HNSW scan can return fewer rows than asked.
    conn.execute("SET hnsw.iterative_scan = strict_order")
    rows = conn.execute(
        f"""
        SELECT {COLUMNS}, 1 - (c.embedding <=> %(vector)s) AS score
        {FROM}
        WHERE {ALLOWED} AND {SOURCES[source]}
        ORDER BY c.embedding <=> %(vector)s
        LIMIT %(limit)s
        """,
        {"vector": query_vector, "role": role, "limit": limit},
    ).fetchall()
    return [Hit(*row) for row in rows]


def fuse(*rankings: list[Hit], limit: int = CANDIDATES) -> list[Hit]:
    """Reciprocal rank fusion: score = sum over lists of 1 / (60 + rank).

    Only positions are used, so keyword and cosine scores never need to be comparable.
    """
    scores: dict[int, float] = {}
    hits: dict[int, Hit] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1 / (RRF_K + rank)
            hits[hit.chunk_id] = hit
    ordered = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
    return [replace(hits[chunk_id], score=scores[chunk_id]) for chunk_id in ordered[:limit]]


def hybrid(
    conn,
    question: str,
    query_vector,
    role: str,
    limit: int = CANDIDATES,
    source: str | None = None,
) -> list[Hit]:
    return fuse(
        keyword(conn, question, role, source=source),
        vector(conn, query_vector, role, source=source),
        limit=limit,
    )


def get_chunk(conn, chunk_id: int, role: str) -> Hit | None:
    """None both when the chunk does not exist and when the role may not see it."""
    row = conn.execute(
        f"SELECT {COLUMNS}, 0.0 {FROM} WHERE c.id = %(id)s AND {ALLOWED}",
        {"id": chunk_id, "role": role},
    ).fetchone()
    return Hit(*row) if row else None
