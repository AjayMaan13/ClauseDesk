"""Three ways to search the chunks, and a way to combine them.

  keyword()  finds chunks that contain the question's words   (exact terms)
  vector()   finds chunks whose meaning is close to the question (paraphrases)
  hybrid()   runs both and merges the two rankings              (best of both)

ACCESS CONTROL: every query below contains the line
    %(role)s = ANY(d.allowed_roles)
so a chunk the user's role may not read is never returned, whichever search ran.
The filter is in the SQL, not applied afterwards in Python, so a forgotten check
cannot leak anything. Keep that line in any new query.
"""

from dataclasses import dataclass, replace

from pgvector import Vector

RRF_K = 60  # the constant in reciprocal rank fusion, see fuse()
CANDIDATES = 20  # how many results each search returns by default

# Optional narrowing, so long contracts cannot crowd out short policies.
# These are fixed strings picked by name; the caller's text never enters the SQL.
SOURCE_FILTERS = {
    None: "TRUE",  # everything
    "policies": "d.doc_type <> 'contract'",
    "contracts": "d.doc_type = 'contract'",
}


def only_document(document_id: int | None) -> str:
    """SQL that limits a search to one document (used to search inside one contract).
    The id itself travels as a query parameter, never inside the SQL text."""
    return "AND d.id = %(document_id)s" if document_id is not None else ""


@dataclass(frozen=True)
class Hit:
    """One search result. The columns in every query below match these fields."""

    chunk_id: int
    source_path: str
    title: str
    section: str | None
    page: int | None
    content: str
    score: float


def keyword(
    conn,
    question: str,
    role: str,
    limit: int = CANDIDATES,
    source: str | None = None,
    normalization: int = 2,
    document_id: int | None = None,
) -> list[Hit]:
    """Postgres full-text search: chunks containing ANY word of the question.

    plainto_tsquery("pay vendor invoice") means "pay AND vendor AND invoice", and
    few chunks contain every word, so we swap the ANDs for ORs.
    Normalization 2 divides the score by the chunk's length. Without it, long
    contract chunks beat short policy sections just by containing more words.
    """
    rows = conn.execute(
        f"""
        WITH q AS (
          SELECT replace(plainto_tsquery('english', %(question)s)::text, '&', '|')::tsquery AS tsq
        )
        SELECT c.id, d.source_path, d.title, c.section, c.page, c.content,
               ts_rank_cd(c.tsv, q.tsq, %(normalization)s) AS score
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        CROSS JOIN q
        WHERE %(role)s = ANY(d.allowed_roles)
          AND {SOURCE_FILTERS[source]}
          {only_document(document_id)}
          AND c.tsv @@ q.tsq
        ORDER BY score DESC, c.id
        LIMIT %(limit)s
        """,
        {
            "question": question,
            "role": role,
            "limit": limit,
            "normalization": normalization,
            "document_id": document_id,
        },
    ).fetchall()
    return [Hit(*row) for row in rows]


def vector(
    conn,
    query_vector,
    role: str,
    limit: int = CANDIDATES,
    source: str | None = None,
    document_id: int | None = None,
) -> list[Hit]:
    """The chunks whose embedding is closest to the question's embedding.

    `<=>` is cosine distance (0 = same direction), so 1 - distance is the
    similarity we report as the score.
    """
    if not isinstance(query_vector, Vector):  # the embedding cache already gives a Vector
        query_vector = Vector(query_vector)

    # The index finds nearest neighbours first and filters after, which can leave
    # fewer rows than asked for. This setting makes it keep scanning until the
    # filter has produced enough.
    conn.execute("SET hnsw.iterative_scan = strict_order")

    rows = conn.execute(
        f"""
        SELECT c.id, d.source_path, d.title, c.section, c.page, c.content,
               1 - (c.embedding <=> %(vector)s) AS score
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE %(role)s = ANY(d.allowed_roles)
          AND {SOURCE_FILTERS[source]}
          {only_document(document_id)}
        ORDER BY c.embedding <=> %(vector)s
        LIMIT %(limit)s
        """,
        {"vector": query_vector, "role": role, "limit": limit, "document_id": document_id},
    ).fetchall()
    return [Hit(*row) for row in rows]


def fuse(*rankings: list[Hit], limit: int = CANDIDATES) -> list[Hit]:
    """Merge rankings with reciprocal rank fusion (RRF).

    Each chunk gets 1 / (60 + position) from every list it appears in, and the
    points are added up. Example, keyword list [A, B], vector list [B, C]:
        A = 1/61                 = 0.0164
        B = 1/62 + 1/61          = 0.0325   <- in both lists, wins
        C = 1/62                 = 0.0161
    Only positions are used, so keyword scores and cosine scores, which are on
    different scales, never have to be compared.
    """
    points: dict[int, float] = {}
    hit_by_id: dict[int, Hit] = {}
    for ranking in rankings:
        for position, hit in enumerate(ranking, start=1):
            points[hit.chunk_id] = points.get(hit.chunk_id, 0.0) + 1 / (RRF_K + position)
            hit_by_id[hit.chunk_id] = hit

    # Most points first; the chunk id breaks ties so the order is always the same.
    best_first = sorted(points, key=lambda chunk_id: (-points[chunk_id], chunk_id))
    return [replace(hit_by_id[i], score=points[i]) for i in best_first[:limit]]


def hybrid(
    conn,
    question: str,
    query_vector,
    role: str,
    limit: int = CANDIDATES,
    source: str | None = None,
    document_id: int | None = None,
) -> list[Hit]:
    keyword_hits = keyword(conn, question, role, source=source, document_id=document_id)
    vector_hits = vector(conn, query_vector, role, source=source, document_id=document_id)
    return fuse(keyword_hits, vector_hits, limit=limit)


def get_chunk(conn, chunk_id: int, role: str) -> Hit | None:
    """Fetch one chunk to show a citation.

    Returns None both when the chunk does not exist and when this role may not
    read it, so the answer never reveals that a forbidden chunk exists.
    """
    row = conn.execute(
        """
        SELECT c.id, d.source_path, d.title, c.section, c.page, c.content, 0.0
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE c.id = %(id)s AND %(role)s = ANY(d.allowed_roles)
        """,
        {"id": chunk_id, "role": role},
    ).fetchone()
    return Hit(*row) if row else None
