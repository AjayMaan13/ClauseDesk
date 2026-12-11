"""Store documents in the database as chunks with vectors.

For each file:  read it  ->  skip it if nothing changed  ->  chunk it
                ->  embed the chunks  ->  save (replacing any older copy).
"""

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from app.ingest import chunk as chunker
from app.ingest.parse import SUPPORTED, IngestError, ParsedDocument, parse_file


@dataclass
class Summary:
    """What a run did. Printed at the end of `python -m app.ingest`."""

    ingested: int = 0
    skipped: int = 0
    chunks: int = 0
    failed: list[str] = field(default_factory=list)


def fingerprint(document: ParsedDocument, model: str) -> str:
    """A hash of everything that should force this file to be ingested again:
    the chunking rules, the embedding model, the access metadata and the text.
    If the stored fingerprint matches, the file is skipped."""
    material = [
        chunker.VERSION,
        model,
        document.metadata.model_dump(mode="json"),
        [(page.number, page.text) for page in document.pages],
    ]
    return hashlib.sha256(json.dumps(material).encode("utf-8")).hexdigest()


def text_to_embed(document: ParsedDocument, piece: chunker.Chunk) -> str:
    """The title and section are added in front, so a short chunk such as
    "Yes, within 5 days." still carries its context into the vector."""
    parts = [document.metadata.title, piece.section, piece.content]
    return "\n".join(part for part in parts if part)


def save_document(conn, document: ParsedDocument, digest: str, pieces, vectors) -> None:
    """Replace the stored copy of a document. All or nothing: a crash half way
    cannot leave a document without chunks or with a mix of old and new."""
    meta = document.metadata
    with conn.transaction():
        conn.execute("DELETE FROM documents WHERE source_path = %s", (document.source_path,))
        (document_id,) = conn.execute(
            "INSERT INTO documents (source_path, title, doc_type, department,"
            " allowed_roles, content_hash, is_synthetic)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id",
            (
                document.source_path,
                meta.title,
                meta.doc_type,
                meta.department,
                list(meta.allowed_roles),
                digest,
                meta.synthetic,
            ),
        ).fetchone()

        rows = [
            (document_id, ordinal, piece.section, piece.page, piece.content, vector)
            for ordinal, (piece, vector) in enumerate(zip(pieces, vectors))
        ]
        with conn.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO chunks (document_id, ordinal, section, page, content, embedding)"
                " VALUES (%s, %s, %s, %s, %s, %s)",
                rows,
            )


def ingest_document(conn, document: ParsedDocument, embedder, summary: Summary) -> None:
    digest = fingerprint(document, embedder.model)

    # 1. Unchanged since last time? Then there is nothing to do.
    stored = conn.execute(
        "SELECT content_hash FROM documents WHERE source_path = %s",
        (document.source_path,),
    ).fetchone()
    if stored and stored[0] == digest:
        summary.skipped += 1
        return

    # 2. Chunk it and embed the chunks. This happens before the database
    #    transaction starts, so the transaction never waits on the network.
    pieces = chunker.chunk(document.pages, markdown=document.markdown)
    vectors = embedder.embed([text_to_embed(document, piece) for piece in pieces])

    # 3. Save it.
    save_document(conn, document, digest, pieces, vectors)
    summary.ingested += 1
    summary.chunks += len(pieces)


def find_files(root: Path) -> Iterator[tuple[Path, str]]:
    """Yield (path, source_path) for every supported file under root.

    source_path is the file's permanent name in the database, for example
    "policies/leave-policy.md". It starts at the folder you pointed at, so it is
    the same on a laptop and inside Docker.
    """
    root = root.resolve()
    if root.is_file():
        paths = [root]
        start = root.parent.parent  # keep the folder name: "policies/leave-policy.md"
    else:
        paths = sorted(root.rglob("*"))
        start = root.parent

    for path in paths:
        if path.is_file() and path.suffix.lower() in SUPPORTED:
            yield path, path.relative_to(start).as_posix()


def ingest_path(conn, root: Path, embedder, summary: Summary | None = None) -> Summary:
    summary = summary or Summary()
    if not root.exists():
        summary.failed.append(f"{root}: not found")
        return summary

    for path, source_path in find_files(root):
        try:
            document = parse_file(path, source_path)
        except IngestError as error:
            # Fail closed. If someone breaks a file's metadata, an old stored
            # copy may allow more people to read it than the file now says.
            # Remove it rather than keep serving it.
            removed = conn.execute(
                "DELETE FROM documents WHERE source_path = %s", (source_path,)
            ).rowcount
            note = " (removed the stored copy)" if removed else ""
            summary.failed.append(f"{error}{note}")
            continue
        ingest_document(conn, document, embedder, summary)

    return summary
