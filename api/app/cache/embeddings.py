"""Never pay twice to embed the same text with the same model.

An embedding is a list of 1,536 numbers that stands for the meaning of a text.
Each one costs an API call, so we remember them in the embedding_cache table,
keyed by (model, hash of the text).

    CachedEmbedder(conn, real_embedder).embed(["a", "b", "c"])
        -> look up all three in the table
        -> ask the real embedder only for the ones not found
        -> store those, and return all three in the original order
"""

import hashlib

from pgvector import Vector


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class CachedEmbedder:
    def __init__(self, conn, embedder):
        # conn must be in autocommit mode, so vectors we already paid for are
        # kept even if the caller fails later.
        self._conn = conn
        self._embedder = embedder
        self.model = embedder.model
        self.hits = 0  # how many texts were found in the cache

    def embed(self, texts: list[str]) -> list[Vector]:
        hashes = [hash_text(text) for text in texts]

        # 1. What do we already have?
        rows = self._conn.execute(
            "SELECT text_hash, embedding FROM embedding_cache"
            " WHERE model = %s AND text_hash = ANY(%s)",
            (self.model, hashes),
        ).fetchall()
        vectors_by_hash = dict(rows)
        self.hits += sum(1 for h in hashes if h in vectors_by_hash)

        # 2. Embed only what is missing. A dict keeps one entry per hash,
        #    so a text that appears twice is embedded once.
        missing = {h: text for h, text in zip(hashes, texts) if h not in vectors_by_hash}
        if missing:
            new_vectors = self._embedder.embed(list(missing.values()))
            for text_hash, vector in zip(missing, new_vectors):
                vectors_by_hash[text_hash] = Vector(vector)

            # 3. Remember them for next time.
            with self._conn.transaction(), self._conn.cursor() as cursor:
                cursor.executemany(
                    "INSERT INTO embedding_cache (model, text_hash, embedding)"
                    " VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
                    [(self.model, h, vectors_by_hash[h]) for h in missing],
                )

        # 4. Same order as the input.
        return [vectors_by_hash[h] for h in hashes]
