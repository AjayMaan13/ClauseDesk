"""Remember verified answers, so a repeated question costs nothing.

An answer is reused only if EVERYTHING that could change it is the same. The key
is a hash of five parts, and a difference in any one of them is a cache miss:

  question        trimmed, lower-cased, extra spaces removed. Nothing smarter:
                  "contracts over $10k" and "contracts under $10k" mean opposite
                  things but look almost the same to an embedding, so a
                  "similar question" cache would hand out wrong answers.
  role            what you may read decides what you may be told
  corpus version  a hash of every document this role can read, so adding or
                  changing a document makes older answers stop matching
  prompt version  a new prompt may answer differently
  model           so may a new model

Only answers that passed the output check (cited, verified) are stored. A
refusal, a retracted answer or a "not found" is never cached.
"""

import hashlib
import json
from dataclasses import dataclass


def normalize_question(question: str) -> str:
    return " ".join(question.lower().split())


def corpus_version(conn, role: str) -> str:
    """A fingerprint of the documents this role can read. Each document's
    content_hash already covers its text, access list and how it was chunked."""
    rows = conn.execute(
        "SELECT source_path, content_hash FROM documents"
        " WHERE %s = ANY(allowed_roles) ORDER BY source_path",
        (role,),
    ).fetchall()
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()[:16]


@dataclass(frozen=True)
class CacheKey:
    key: str
    role: str
    corpus_version: str
    prompt_version: str
    model: str


def make_key(conn, question: str, role: str, prompt_version: str, model: str) -> CacheKey:
    version = corpus_version(conn, role)
    parts = [normalize_question(question), role, version, prompt_version, model]
    digest = hashlib.sha256(json.dumps(parts).encode()).hexdigest()
    return CacheKey(digest, role, version, prompt_version, model)


@dataclass(frozen=True)
class CachedAnswer:
    answer: str
    citations: list[int]


def lookup(conn, key: CacheKey) -> CachedAnswer | None:
    """The stored answer, or None. Counts the hit."""
    row = conn.execute(
        "UPDATE answer_cache SET hits = hits + 1 WHERE key = %s RETURNING answer, citations",
        (key.key,),
    ).fetchone()
    if row is None:
        return None
    answer, citations = row

    # Belt and braces: every cited chunk must still exist and be readable by this role.
    (readable,) = conn.execute(
        "SELECT count(*) FROM chunks c JOIN documents d ON d.id = c.document_id"
        " WHERE c.id = ANY(%s) AND %s = ANY(d.allowed_roles)",
        (citations, key.role),
    ).fetchone()
    if readable != len(set(citations)):
        return None
    return CachedAnswer(answer, citations)


def store(conn, key: CacheKey, answer: str, citations: list[int]) -> None:
    conn.execute(
        "INSERT INTO answer_cache (key, role, corpus_version, prompt_version, model, answer, citations)"
        " VALUES (%s, %s, %s, %s, %s, %s, %s)"
        " ON CONFLICT (key) DO UPDATE SET answer = EXCLUDED.answer, citations = EXCLUDED.citations",
        (key.key, key.role, key.corpus_version, key.prompt_version, key.model, answer, citations),
    )
