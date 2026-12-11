"""Never pay twice to embed the same text with the same model."""

import hashlib

from pgvector import Vector


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class CachedEmbedder:
    def __init__(self, conn, embedder):
        """conn must be in autocommit mode, so paid-for vectors are kept
        even if the caller fails afterwards."""
        self._conn = conn
        self._embedder = embedder
        self.model = embedder.model
        self.hits = 0

    def embed(self, texts: list[str]) -> list[Vector]:
        hashes = [_hash(text) for text in texts]
        found = dict(
            self._conn.execute(
                "SELECT text_hash, embedding FROM embedding_cache"
                " WHERE model = %s AND text_hash = ANY(%s)",
                (self.model, hashes),
            ).fetchall()
        )
        missing = {h: text for h, text in zip(hashes, texts) if h not in found}
        self.hits += sum(1 for h in hashes if h in found)

        if missing:
            vectors = self._embedder.embed(list(missing.values()))
            for text_hash, vector in zip(missing, vectors):
                found[text_hash] = Vector(vector)
            with self._conn.transaction(), self._conn.cursor() as cursor:
                cursor.executemany(
                    "INSERT INTO embedding_cache (model, text_hash, embedding)"
                    " VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
                    [(self.model, h, found[h]) for h in missing],
                )

        return [found[h] for h in hashes]
